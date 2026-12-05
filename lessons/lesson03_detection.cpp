#include "lessons.hpp"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <vector>

namespace training {
namespace {
// ============================================================================
// 第 3 讲：装甲板检测。
//
// 思路（经典 RoboMaster 灯条检测）：
//   1. 敌方颜色分割：仿真器己方固定红方、敌方恒为蓝方，故只检测蓝色；
//   2. 灯条 = “蓝色” 且 “高亮”（LED 灯条比车身蓝得更亮，用来和车身区分）；
//   3. 形态学清理 → 轮廓 → minAreaRect 提取细长条状的灯条；
//   4. 左右两条灯条按几何约束配对成一块装甲板；
//   5. 由两条灯条的外沿 4 角点给出板框（左上、右上、右下、左下）。
//
// 所有阈值都集中在下面，方便按实际仿真画面标定。
// ============================================================================

// ---- 颜色与亮度（OpenCV HSV，H∈[0,179]，S/V∈[0,255]）----
constexpr int kBlueHueLow = 80;    // 包含青蓝色灯条
constexpr int kBlueHueHigh = 150;  // 放宽到高色相蓝青色
constexpr int kBlueSatLow = 35;    // 允许低饱和的蓝色灯光
constexpr int kBlueValLow = 30;    // 保留暗处蓝色灯条
constexpr int kBrightValLow = 130; // 降低高亮下限，扩大高光范围
constexpr int kBrightValHigh = 230; // 避免大面积高亮区域把阈值抬到255
constexpr double kAdaptiveBrightPercentile = 0.80;

// ---- 灯条几何 ----
constexpr double kMinLightBarAreaPx = 5.0; // 单根灯条最小面积（px²），滤噪
// 第三讲保留较小的真实候选；第四讲对普通捕获仍使用更严格的面积门限。
constexpr double kMinArmorAreaPx = 12.0;   // 配对后装甲板最小面积（px²）
constexpr double kMinBarAspect = 2.0;      // 灯条长/宽最小比（细长条状）
constexpr double kMaxBarTiltDeg = 30.0;    // 灯条相对竖直的最大倾角
constexpr double kThickBarMinLengthPx = 25.0;       // 粗灯条判定最小长度
constexpr double kThickBarMinAverageWidthPx = 3.0;  // 平均厚度阈值
constexpr double kThickBarMinRectangularity = 0.50; // 粗灯条最小填充度

// ---- 配对成板 ----
constexpr double kMaxLenRatio = 2.2;       // 左右灯条长度比上限
constexpr double kMaxCenterYDiff = 0.75;   // 左右灯条中心 y 差 / 平均长度
constexpr double kMinPairDist = 0.65;      // 左右灯条水平间距 / 平均长度（下限）
constexpr double kMaxPairDist = 4.5;       // 同上（上限）
constexpr double kMaxTiltDiffDeg = 20.0;   // 左右灯条倾角差上限
constexpr double kMaxParallelTiltDiffDeg = 12.0; // 宽间距配对的灯条轴线差上限
constexpr double kParallelStrictMinDistRatio = 1.5; // 启用严格平行度的间距比
constexpr double kMaxEndpointYDiff = 0.6;  // 上下端点错位 / 平均灯条长度
constexpr double kMaxArmorWidthRatio = 1.8;// 顶边宽度 / 底边宽度上限
constexpr double kMaxEdgeAngleDiffDeg = 15.0; // 顶边与底边最大平行误差
constexpr double kArmorNmsOverlap = 0.55;  // 重叠面积 / 较小装甲板面积

// ---- 大小板 ----
// 板宽 / 灯条高 大于该值判为大板。真实小装甲约 135/55≈2.45，大装甲约 230/55≈4.2。
constexpr double kLargeArmorRatio = 3.2;
constexpr double kLargeArmorMaxLenRatio = 1.45;      // 大板左右灯条长度比上限
constexpr double kLargeArmorMaxBarWidthRatio = 1.6;  // 大板左右灯条宽度比上限
constexpr double kLargeArmorMaxEndpointYDiff = 0.35; // 大板端点错位 / 平均长度
constexpr double kInterveningBarMinLengthRatio = 0.5; // 有效中间灯条的最低相对长度
constexpr double kMaxCornerRefineShiftPx = 2.5;
constexpr double kShapePenaltyStart = 0.30;
constexpr double kExtremeShapeFactor = 0.65;

// 一条灯条的图像观测。
struct LightBar {
  cv::Point2f tl, tr, br, bl;  // 灯条自身 4 角（图像坐标）
  cv::Point2f center;          // 灯条中心
  double length;               // 灯条高（长边，px）
  double width;                // 灯条宽（短边，px）
  double tilt_deg;             // 相对竖直的倾角，0=竖直
  double quality;              // 灯条轮廓与拟合质量，0~1
  double rectangularity;       // 轮廓面积 / 最小外接矩形面积
  double rect_length;          // 最小外接矩形长边
  double average_width;        // 轮廓面积 / 最小外接矩形长边
};

struct BarQualityMetrics {
  double rectangularity = 0.0;
  double edge_fit = 0.0;
  double side_parallel = 0.0;
  double width_balance = 0.0;
};

struct PatternScore {
  double score = 0.0;
  double blue_penalty = 0.0;
  double blue_fraction = 0.0;
  double bright_fraction = 0.0;
  double component_fraction = 0.0;
  double center_score = 0.0;
  double contrast = 0.0;
  double central_mean = 0.0;
  int central_max = 0;
  double otsu_threshold = 0.0;
  int bright_threshold = 0;
  int bright_pixels = 0;
  int saturated_bright_pixels = 0;
  int gray_above_threshold = 0;
  int center_gray = 0;
  double saturated_hue_mean_deg = -1.0;
  int saturated_blue_pixels = 0;
  int saturated_green_pixels = 0;
  int saturated_red_pixels = 0;
  int saturated_magenta_pixels = 0;
  double saturated_component_fraction = 0.0;
  double saturated_component_dx = 0.0;
  double saturated_component_dy = 0.0;
  bool saturated_component_at_center = false;
  double size_reliability = 0.0;
};

bool intersectLines(const cv::Vec4f& first, const cv::Vec4f& second,
                    cv::Point2f& intersection) {
  const cv::Point2f d1(first[0], first[1]);
  const cv::Point2f d2(second[0], second[1]);
  const cv::Point2f p1(first[2], first[3]);
  const cv::Point2f p2(second[2], second[3]);
  const double denominator = d1.x * d2.y - d1.y * d2.x;
  if (std::abs(denominator) < 1e-6) return false;

  const cv::Point2f delta = p2 - p1;
  const double t = (delta.x * d2.y - delta.y * d2.x) / denominator;
  intersection = p1 + static_cast<float>(t) * d1;
  return std::isfinite(intersection.x) && std::isfinite(intersection.y);
}

// 用轮廓估计灯条主方向，拟合左右长边并求四个交点。
// 拟合失败时调用方会使用 minAreaRect 的四个顶点作为兜底。
bool fitLightBarCorners(const std::vector<cv::Point>& contour,
                        cv::Point2f pts[4],
                        BarQualityMetrics& quality_metrics) {
  quality_metrics.edge_fit = 0.0;
  quality_metrics.side_parallel = 0.0;
  if (contour.size() < 8) return false;

  cv::Point2d center(0.0, 0.0);
  for (const auto& point : contour) center += cv::Point2d(point.x, point.y);
  center *= 1.0 / contour.size();

  double cxx = 0.0, cyy = 0.0, cxy = 0.0;
  for (const auto& point : contour) {
    const double dx = point.x - center.x;
    const double dy = point.y - center.y;
    cxx += dx * dx;
    cyy += dy * dy;
    cxy += dx * dy;
  }

  const double angle = 0.5 * std::atan2(2.0 * cxy, cxx - cyy);
  cv::Point2d long_axis(std::cos(angle), std::sin(angle));
  if (long_axis.y < 0.0) long_axis *= -1.0;
  const cv::Point2d short_axis(-long_axis.y, long_axis.x);

  std::vector<double> long_coordinates;
  long_coordinates.reserve(contour.size());
  double min_short = std::numeric_limits<double>::infinity();
  double max_short = -std::numeric_limits<double>::infinity();
  for (const auto& point : contour) {
    const cv::Point2d offset(point.x - center.x, point.y - center.y);
    long_coordinates.push_back(offset.dot(long_axis));
    const double s = offset.dot(short_axis);
    min_short = std::min(min_short, s);
    max_short = std::max(max_short, s);
  }
  std::sort(long_coordinates.begin(), long_coordinates.end());
  const std::size_t low_index =
      static_cast<std::size_t>(0.02 * (long_coordinates.size() - 1));
  const std::size_t high_index =
      static_cast<std::size_t>(0.98 * (long_coordinates.size() - 1));
  const double t_min = long_coordinates[low_index];
  const double t_max = long_coordinates[high_index];
  const double length = t_max - t_min;
  const double width = max_short - min_short;
  if (length < 4.0 || width < 1.0) return false;

  std::vector<cv::Point2f> negative_side;
  std::vector<cv::Point2f> positive_side;
  negative_side.reserve(contour.size());
  positive_side.reserve(contour.size());
  for (const auto& point : contour) {
    const cv::Point2d offset(point.x - center.x, point.y - center.y);
    const double t = offset.dot(long_axis);
    const double s = offset.dot(short_axis);
    if (t < t_min + 0.08 * length || t > t_max - 0.08 * length) continue;
    if (s < -0.20 * width) {
      negative_side.emplace_back(static_cast<float>(point.x),
                                 static_cast<float>(point.y));
    } else if (s > 0.20 * width) {
      positive_side.emplace_back(static_cast<float>(point.x),
                                 static_cast<float>(point.y));
    }
  }
  if (negative_side.size() < 3 || positive_side.size() < 3) return false;

  cv::Vec4f negative_line;
  cv::Vec4f positive_line;
  cv::fitLine(negative_side, negative_line, cv::DIST_HUBER, 0, 0.01, 0.01);
  cv::fitLine(positive_side, positive_line, cv::DIST_HUBER, 0, 0.01, 0.01);
  if (!std::isfinite(negative_line[0]) || !std::isfinite(negative_line[1]) ||
      !std::isfinite(positive_line[0]) || !std::isfinite(positive_line[1])) {
    return false;
  }

  const auto meanLineDistance = [](const std::vector<cv::Point2f>& points,
                                   const cv::Vec4f& line) {
    const double dx = line[0];
    const double dy = line[1];
    const double direction_length = std::hypot(dx, dy);
    if (direction_length < 1e-9 || points.empty()) {
      return std::numeric_limits<double>::infinity();
    }

    double distance_sum = 0.0;
    for (const auto& point : points) {
      distance_sum += std::abs((point.x - line[2]) * dy -
                               (point.y - line[3]) * dx) /
                      direction_length;
    }
    return distance_sum / static_cast<double>(points.size());
  };

  const double mean_edge_error =
      0.5 * (meanLineDistance(negative_side, negative_line) +
             meanLineDistance(positive_side, positive_line));
  quality_metrics.edge_fit =
      std::clamp(1.0 - mean_edge_error / std::max(width, 1.0), 0.0, 1.0);

  const cv::Point2d negative_direction(negative_line[0], negative_line[1]);
  const cv::Point2d positive_direction(positive_line[0], positive_line[1]);
  const double direction_cross =
      negative_direction.x * positive_direction.y -
      negative_direction.y * positive_direction.x;
  const double direction_dot =
      negative_direction.x * positive_direction.x +
      negative_direction.y * positive_direction.y;
  const double side_angle_diff =
      std::atan2(std::abs(direction_cross), std::abs(direction_dot)) *
      180.0 / kPi;
  quality_metrics.side_parallel =
      std::clamp(1.0 - side_angle_diff / 15.0, 0.0, 1.0);

  const cv::Point2f top_point(
      static_cast<float>(center.x + t_min * long_axis.x),
      static_cast<float>(center.y + t_min * long_axis.y));
  const cv::Point2f bottom_point(
      static_cast<float>(center.x + t_max * long_axis.x),
      static_cast<float>(center.y + t_max * long_axis.y));
  const cv::Vec4f top_line(
      static_cast<float>(short_axis.x), static_cast<float>(short_axis.y),
      top_point.x, top_point.y);
  const cv::Vec4f bottom_line(
      static_cast<float>(short_axis.x), static_cast<float>(short_axis.y),
      bottom_point.x, bottom_point.y);

  return intersectLines(negative_line, top_line, pts[0]) &&
         intersectLines(positive_line, top_line, pts[1]) &&
         intersectLines(positive_line, bottom_line, pts[2]) &&
         intersectLines(negative_line, bottom_line, pts[3]);
}

// 由灯条轮廓生成 tl/tr/br/bl，并计算长度、宽度和倾角。
// 图像坐标 y 向下，故竖直向下的方向向量为 (0,+1)。
LightBar makeLightBar(const std::vector<cv::Point>& contour,
                      const cv::Mat& gray) {
  LightBar b{};
  BarQualityMetrics quality_metrics;
  cv::Point2f pts[4];
  const cv::RotatedRect min_rect = cv::minAreaRect(contour);
  min_rect.points(pts);

  const double contour_area = std::abs(cv::contourArea(contour));
  const double rect_area = std::max(
      static_cast<double>(min_rect.size.width) * min_rect.size.height, 1e-6);
  quality_metrics.rectangularity = std::clamp(
      contour_area / rect_area, 0.0, 1.0);
  const double rect_length = std::max(
      static_cast<double>(min_rect.size.width),
      static_cast<double>(min_rect.size.height));

  cv::Point2f fitted_pts[4];
  if (fitLightBarCorners(contour, fitted_pts, quality_metrics)) {
    for (int i = 0; i < 4; ++i) pts[i] = fitted_pts[i];
  }

  // 对初始角点做浅窗口亚像素修正；位移过大时保留几何拟合结果。
  if (!gray.empty()) {
    std::vector<cv::Point2f> refined(pts, pts + 4);
    cv::cornerSubPix(gray, refined, cv::Size(5, 5), cv::Size(-1, -1),
                     cv::TermCriteria(cv::TermCriteria::EPS |
                                          cv::TermCriteria::COUNT,
                                      20, 0.01));
    bool valid = true;
    for (int i = 0; i < 4; ++i) {
      const bool finite = std::isfinite(refined[i].x) &&
                          std::isfinite(refined[i].y);
      if (!finite || cv::norm(refined[i] - pts[i]) >
                         kMaxCornerRefineShiftPx) {
        valid = false;
        break;
      }
    }
    if (valid) {
      for (int i = 0; i < 4; ++i) pts[i] = refined[i];
    }
  }

  // 按 y 分成上边两点、下边两点。
  std::sort(pts, pts + 4,
            [](const cv::Point2f& a, const cv::Point2f& b) { return a.y < b.y; });
  // sort( 起始地址，终止地址，Lambda表达式[](接收参数){排序核心规则} );
  // Lambda表达式 匿名小函数 用于简单只使用一次的排序规则，省去定义步骤
  // [] 身份证，告诉用到匿名函数
  b.tl = (pts[0].x <= pts[1].x) ? pts[0] : pts[1];  // 上边 x 小者
  b.tr = (pts[0].x <= pts[1].x) ? pts[1] : pts[0];  // 上边 x 大者
  b.bl = (pts[2].x <= pts[3].x) ? pts[2] : pts[3];  // 下边 x 小者
  b.br = (pts[2].x <= pts[3].x) ? pts[3] : pts[2];  // 下边 x 大者

  const cv::Point2f top = (b.tl + b.tr) * 0.5f;
  const cv::Point2f bot = (b.bl + b.br) * 0.5f;
  b.center = (top + bot) * 0.5f;

  const cv::Point2f d = bot - top;                 // 从上到下的长轴方向
  b.length = std::sqrt(d.x * d.x + d.y * d.y);
  b.width = 0.5 * (cv::norm(b.tr - b.tl) + cv::norm(b.br - b.bl));
  b.tilt_deg = std::atan2(d.x, d.y) * 180.0 / kPi;  // atan2(水平, 竖直)，0=竖直

  const double top_width = cv::norm(b.tr - b.tl);
  const double bottom_width = cv::norm(b.br - b.bl);
  quality_metrics.width_balance =
      std::min(top_width, bottom_width) /
      std::max({top_width, bottom_width, 1e-6});
  b.rectangularity = quality_metrics.rectangularity;
  b.rect_length = rect_length;
  b.average_width = contour_area / std::max(rect_length, 1e-6);
  b.quality = std::clamp(
      0.30 * quality_metrics.rectangularity +
          0.30 * quality_metrics.edge_fit +
          0.25 * quality_metrics.side_parallel +
          0.15 * quality_metrics.width_balance,
      0.0, 1.0);
  return b;
}

bool isThickBar(const LightBar& bar) {
  return bar.rect_length >= kThickBarMinLengthPx &&
         bar.average_width >= kThickBarMinAverageWidthPx;
}

int adaptiveBrightnessThreshold(const cv::Mat& hsv,
                                const cv::Mat& blue_mask) {
  cv::Mat value;
  cv::extractChannel(hsv, value, 2);

  int histogram[256] = {};
  for (int row = 0; row < value.rows; ++row) {
    const unsigned char* values = value.ptr<unsigned char>(row);
    const unsigned char* mask = blue_mask.ptr<unsigned char>(row);
    for (int col = 0; col < value.cols; ++col) {
      if (mask[col] != 0) ++histogram[values[col]];
    }
  }

  long long total = 0;
  for (int i = 0; i < 256; ++i) total += histogram[i];
  if (total == 0) return kBrightValLow;

  const long long target =
      static_cast<long long>(total * kAdaptiveBrightPercentile);
  long long cumulative = 0;
  int percentile = kBrightValLow;
  for (int i = 0; i < 256; ++i) {
    cumulative += histogram[i];
    if (cumulative >= target) {
      percentile = i;
      break;
    }
  }
  return std::clamp(percentile, kBrightValLow, kBrightValHigh);
}

double cross2d(const cv::Point2f& a, const cv::Point2f& b) {
  return static_cast<double>(a.x) * b.y -
         static_cast<double>(a.y) * b.x;
}

bool isConvexQuadrilateral(const std::array<cv::Point2f, 4>& corners) {
  bool positive = false;
  bool negative = false;
  for (std::size_t i = 0; i < corners.size(); ++i) {
    const cv::Point2f a = corners[(i + 1) % 4] - corners[i];
    const cv::Point2f b = corners[(i + 2) % 4] - corners[(i + 1) % 4];
    const double value = cross2d(a, b);
    if (std::abs(value) < 1e-3) return false;
    positive = positive || value > 0.0;
    negative = negative || value < 0.0;
    if (positive && negative) return false;
  }
  return true;
}

double edgeAngleDifferenceDeg(const cv::Point2f& a, const cv::Point2f& b,
                              const cv::Point2f& c, const cv::Point2f& d) {
  const cv::Point2f first = b - a;
  const cv::Point2f second = d - c;
  const double angle = std::atan2(std::abs(cross2d(first, second)),
                                  static_cast<double>(first.dot(second)));
  return std::abs(angle) * 180.0 / kPi;
}

double armorArea(const Armor& armor) {
  const std::vector<cv::Point2f> polygon(armor.corners.begin(),
                                          armor.corners.end());
  return std::abs(cv::contourArea(polygon));
}

double armorOverlapRatio(const Armor& a, const Armor& b) {
  std::vector<cv::Point2f> first(a.corners.begin(), a.corners.end());
  std::vector<cv::Point2f> second(b.corners.begin(), b.corners.end());
  std::vector<cv::Point2f> intersection;
  if (cv::intersectConvexConvex(first, second, intersection, true) <= 0) {
    return 0.0;
  }
  const double intersection_area =
      std::abs(cv::contourArea(intersection));
  const double smaller_area = std::min(armorArea(a), armorArea(b));
  if (smaller_area <= 1e-6) return 0.0;
  return intersection_area / smaller_area;
}

double triangularSizeScore(double value, double expected, double tolerance) {
  return std::clamp(1.0 - std::abs(value - expected) / tolerance,
                    0.0, 1.0);
}

// 将候选装甲板透视归一化后检查中央是否存在灰白目标图案。
// 返回值范围约为 [-1, 1]：正数支持真实装甲板，负数支持纯灯板或错误跨板配对。
PatternScore armorInteriorPatternScore(const cv::Mat& image,
                                       const Armor& armor) {
  constexpr float kCanonicalWidth = 100.0F;
  constexpr float kCanonicalHeight = 50.0F;
  const std::array<cv::Point2f, 4> destination = {
      cv::Point2f(0.0F, 0.0F),
      cv::Point2f(kCanonicalWidth - 1.0F, 0.0F),
      cv::Point2f(kCanonicalWidth - 1.0F, kCanonicalHeight - 1.0F),
      cv::Point2f(0.0F, kCanonicalHeight - 1.0F)};
  const cv::Mat transform =
      cv::getPerspectiveTransform(armor.corners.data(), destination.data());

  cv::Mat rectified;
  cv::warpPerspective(
      image, rectified, transform,
      cv::Size(static_cast<int>(kCanonicalWidth),
               static_cast<int>(kCanonicalHeight)),
      cv::INTER_LINEAR, cv::BORDER_REPLICATE);
  if (rectified.empty()) return {};

  cv::Mat gray;
  cv::Mat hsv;
  cv::cvtColor(rectified, gray, cv::COLOR_BGR2GRAY);
  cv::cvtColor(rectified, hsv, cv::COLOR_BGR2HSV);

  const cv::Rect central_roi(18, 8, 64, 34);
  const cv::Mat central_gray = gray(central_roi);
  const cv::Mat central_hsv = hsv(central_roi);

  const double projected_width =
      0.5 * (cv::norm(armor.corners[1] - armor.corners[0]) +
             cv::norm(armor.corners[2] - armor.corners[3]));
  const double projected_height =
      0.5 * (cv::norm(armor.corners[3] - armor.corners[0]) +
             cv::norm(armor.corners[2] - armor.corners[1]));
  const double size_reliability =
      std::clamp(std::min(projected_width / 30.0,
                          projected_height / 12.0),
                 0.0, 1.0);

  cv::Mat otsu;
  const double otsu_threshold =
      cv::threshold(central_gray, otsu, 0.0, 255.0,
                    cv::THRESH_BINARY | cv::THRESH_OTSU);
  const int bright_threshold =
      std::max(45, static_cast<int>(otsu_threshold));

  cv::Mat pattern_mask =
      cv::Mat::zeros(central_gray.size(), CV_8UC1);
  int blue_pixels = 0;
  int bright_pixels = 0;
  int saturated_bright_pixels = 0;
  int gray_above_threshold = 0;
  double saturated_hue_sin = 0.0;
  double saturated_hue_cos = 0.0;
  int saturated_blue_pixels = 0;
  int saturated_green_pixels = 0;
  int saturated_red_pixels = 0;
  int saturated_magenta_pixels = 0;
  cv::Mat saturated_mask =
      cv::Mat::zeros(central_gray.size(), CV_8UC1);
  for (int row = 0; row < central_gray.rows; ++row) {
    const auto* gray_values = central_gray.ptr<unsigned char>(row);
    const auto* hsv_values = central_hsv.ptr<cv::Vec3b>(row);
    auto* mask_values = pattern_mask.ptr<unsigned char>(row);
    for (int col = 0; col < central_gray.cols; ++col) {
      const auto& pixel = hsv_values[col];
      const bool blue =
          pixel[0] >= kBlueHueLow && pixel[0] <= kBlueHueHigh &&
          pixel[1] >= 45 && pixel[2] >= 50;
      if (blue) ++blue_pixels;
      if (gray_values[col] >= bright_threshold) {
        ++gray_above_threshold;
        if (pixel[1] < 75) {
          mask_values[col] = 255;
          ++bright_pixels;
        } else {
          ++saturated_bright_pixels;
          saturated_mask.at<unsigned char>(row, col) = 255;
          const double hue_rad =
              static_cast<double>(pixel[0]) * 2.0 * kPi / 180.0;
          saturated_hue_sin += std::sin(hue_rad);
          saturated_hue_cos += std::cos(hue_rad);
          if (pixel[0] >= 80 && pixel[0] <= 150) {
            ++saturated_blue_pixels;
          } else if (pixel[0] >= 35 && pixel[0] < 80) {
            ++saturated_green_pixels;
          } else if (pixel[0] <= 10 || pixel[0] >= 160) {
            ++saturated_red_pixels;
          } else {
            ++saturated_magenta_pixels;
          }
        }
      }
    }
  }

  const double central_area =
      static_cast<double>(central_gray.rows * central_gray.cols);
  const double blue_ratio = blue_pixels / central_area;
  PatternScore result;
  result.size_reliability = size_reliability;
  if (blue_ratio > 0.08) {
    result.blue_penalty =
        std::clamp(0.25 + 0.75 * blue_ratio, 0.25, 0.65);
  }
  result.blue_fraction = blue_ratio;

  cv::Mat labels;
  cv::Mat stats;
  cv::Mat centroids;
  const int component_count = cv::connectedComponentsWithStats(
      pattern_mask, labels, stats, centroids, 8, CV_32S);
  double largest_pattern_area = 0.0;
  cv::Point2d largest_pattern_center(
      central_gray.cols * 0.5, central_gray.rows * 0.5);
  for (int i = 1; i < component_count; ++i) {
    const double area =
        static_cast<double>(stats.at<int>(i, cv::CC_STAT_AREA));
    if (area > largest_pattern_area) {
      largest_pattern_area = area;
      largest_pattern_center =
          cv::Point2d(centroids.at<double>(i, 0),
                      centroids.at<double>(i, 1));
    }
  }

  const double bright_fraction = bright_pixels / central_area;
  const double component_fraction = largest_pattern_area / central_area;
  const double gray_mean = cv::mean(central_gray)[0] / 255.0;
  double central_min_value = 0.0;
  double central_max_value = 0.0;
  cv::minMaxLoc(central_gray, &central_min_value, &central_max_value);
  const int center_gray = central_gray.at<unsigned char>(
      central_gray.rows / 2, central_gray.cols / 2);
  double saturated_component_area = 0.0;
  cv::Point2d saturated_component_center(
      central_gray.cols * 0.5, central_gray.rows * 0.5);
  if (saturated_bright_pixels > 0) {
    cv::Mat labels;
    cv::Mat stats;
    cv::Mat centroids;
    const int component_count = cv::connectedComponentsWithStats(
        saturated_mask, labels, stats, centroids, 8, CV_32S);
    for (int i = 1; i < component_count; ++i) {
      const double area =
          static_cast<double>(stats.at<int>(i, cv::CC_STAT_AREA));
      if (area > saturated_component_area) {
        saturated_component_area = area;
        saturated_component_center =
            cv::Point2d(centroids.at<double>(i, 0),
                        centroids.at<double>(i, 1));
      }
    }
  }
  const double bright_mean =
      bright_pixels > 0
          ? cv::mean(central_gray, pattern_mask)[0] / 255.0
          : gray_mean;
  const double contrast = std::max(0.0, bright_mean - gray_mean);
  const double center_distance =
      std::hypot(largest_pattern_center.x - central_gray.cols * 0.5,
                 largest_pattern_center.y - central_gray.rows * 0.5);
  const double center_score =
      largest_pattern_area > 0.0
          ? std::clamp(1.0 - center_distance /
                                   (0.80 * std::min(central_gray.cols,
                                                    central_gray.rows)),
                       0.0, 1.0)
          : 0.0;

  const double fraction_score =
      std::clamp((bright_fraction - 0.010) / 0.100, 0.0, 1.0);
  const double component_score =
      std::clamp((component_fraction - 0.005) / 0.080, 0.0, 1.0);
  const double contrast_score =
      std::clamp(contrast / 0.180, 0.0, 1.0);
  const double pattern_strength =
      0.40 * fraction_score + 0.35 * component_score +
      0.10 * center_score + 0.15 * contrast_score;
  result.score = std::clamp(
      (1.7 * pattern_strength - 0.40) *
          (0.35 + 0.65 * size_reliability),
      -1.0, 1.0);
  result.bright_fraction = bright_fraction;
  result.component_fraction = component_fraction;
  result.center_score = center_score;
  result.contrast = contrast;
  result.central_mean = gray_mean;
  result.central_max = cvRound(central_max_value);
  result.otsu_threshold = otsu_threshold;
  result.bright_threshold = bright_threshold;
  result.bright_pixels = bright_pixels;
  result.saturated_bright_pixels = saturated_bright_pixels;
  result.gray_above_threshold = gray_above_threshold;
  result.center_gray = center_gray;
  if (saturated_bright_pixels > 0) {
    result.saturated_hue_mean_deg =
        std::atan2(saturated_hue_sin, saturated_hue_cos) *
        180.0 / (2.0 * kPi);
    if (result.saturated_hue_mean_deg < 0.0) {
      result.saturated_hue_mean_deg += 180.0;
    }
  }
  result.saturated_blue_pixels = saturated_blue_pixels;
  result.saturated_green_pixels = saturated_green_pixels;
  result.saturated_red_pixels = saturated_red_pixels;
  result.saturated_magenta_pixels = saturated_magenta_pixels;
  result.saturated_component_fraction =
      saturated_component_area / central_area;
  result.saturated_component_dx =
      (saturated_component_center.x - central_gray.cols * 0.5) /
      std::max(central_gray.cols * 0.5, 1.0);
  result.saturated_component_dy =
      (saturated_component_center.y - central_gray.rows * 0.5) /
      std::max(central_gray.rows * 0.5, 1.0);
  result.saturated_component_at_center =
      std::abs(result.saturated_component_dx) <= 0.25 &&
      std::abs(result.saturated_component_dy) <= 0.25;
  return result;
}

// 一块装甲板只应使用左右相邻的两根灯条。若配对区间内还有足够长的第三根
// 灯条，说明当前配对跳过了中间灯条，拒绝该组合。
bool hasInterveningBar(const std::vector<LightBar>& bars, int first_index,
                       int second_index) {
  const LightBar& first = bars[first_index];
  const LightBar& second = bars[second_index];
  const double shorter_length = std::min(first.length, second.length);
  if (shorter_length <= 1e-6) return false;

  const double min_x = std::min(first.center.x, second.center.x);
  const double max_x = std::max(first.center.x, second.center.x);
  const double pair_top =
      std::min({first.tl.y, first.tr.y, second.tl.y, second.tr.y});
  const double pair_bottom =
      std::max({first.bl.y, first.br.y, second.bl.y, second.br.y});

  for (int i = 0; i < static_cast<int>(bars.size()); ++i) {
    if (i == first_index || i == second_index) continue;
    const LightBar& candidate = bars[i];
    if (candidate.length < kInterveningBarMinLengthRatio * shorter_length) {
      continue;
    }
    if (candidate.center.x <= min_x || candidate.center.x >= max_x) continue;

    const double candidate_top =
        std::min({candidate.tl.y, candidate.tr.y});
    const double candidate_bottom =
        std::max({candidate.bl.y, candidate.br.y});
    const double vertical_overlap =
        std::min(pair_bottom, candidate_bottom) -
        std::max(pair_top, candidate_top);
    if (vertical_overlap > 0.25 * shorter_length) return true;
  }
  return false;
}

// 尝试把两条灯条配成一块板。成功返回 Armor，否则返回 std::nullopt。
std::optional<Armor> tryPair(const LightBar& a, const LightBar& b,
                             bool relaxed) {
  // 保证 left 在左（x 小）、right 在右（x 大）。
  const LightBar* left = &a;
  const LightBar* right = &b;
  if (left->center.x > right->center.x) std::swap(left, right);
  // 这里swap不能直接交换a，b  a，b被设为const无法修改内容  所以引入指针

  const double len = 0.5 * (left->length + right->length);
  const double dist = right->center.x - left->center.x;      // > 0
  const double dy = std::abs(left->center.y - right->center.y);
  const double dtilt = std::abs(left->tilt_deg - right->tilt_deg);
  const double distance_ratio = dist / len;
  const double lenRatio =
      std::max(left->length, right->length) / std::min(left->length, right->length);
  const cv::Point2f top_left = left->tl;
  const cv::Point2f top_right = right->tr;
  const cv::Point2f bottom_right = right->br;
  const cv::Point2f bottom_left = left->bl;
  const double top_width = cv::norm(top_right - top_left);
  const double bottom_width = cv::norm(bottom_right - bottom_left);
  const double min_width = std::min(top_width, bottom_width);
  const double max_width = std::max(top_width, bottom_width);
  const double width_ratio = max_width / std::max(min_width, 1e-6);
  const double endpoint_y_error =
      std::max(std::abs(top_left.y - top_right.y),
               std::abs(bottom_left.y - bottom_right.y));
  const double edge_angle_diff =
      edgeAngleDifferenceDeg(top_left, top_right, bottom_left, bottom_right);

  const double max_length_ratio = relaxed ? 3.0 : kMaxLenRatio;
  const double max_center_y_diff = relaxed ? 1.05 : kMaxCenterYDiff;
  const double min_pair_distance = relaxed ? 0.50 : kMinPairDist;
  const double max_pair_distance = relaxed ? 5.0 : kMaxPairDist;
  const double max_width_ratio = relaxed ? 2.2 : kMaxArmorWidthRatio;
  const double max_endpoint_diff = relaxed ? 0.90 : kMaxEndpointYDiff;
  const double max_edge_angle_diff =
      relaxed ? 20.0 : kMaxEdgeAngleDiffDeg;
  const double max_tilt_diff =
      distance_ratio >= kParallelStrictMinDistRatio
          ? (relaxed ? 18.0 : kMaxParallelTiltDiffDeg)
          : (relaxed ? 25.0 : kMaxTiltDiffDeg);

  if (lenRatio > max_length_ratio) {
    return std::nullopt;
  }
  if (dy > max_center_y_diff * len) {
    return std::nullopt;
  }
  if (dist < min_pair_distance * len ||
      dist > max_pair_distance * len) {
    return std::nullopt;
  }
  if (min_width < min_pair_distance * len ||
      max_width > max_pair_distance * len) {
    return std::nullopt;
  }
  if (width_ratio > max_width_ratio) {
    return std::nullopt;
  }
  if (endpoint_y_error > max_endpoint_diff * len) {
    return std::nullopt;
  }
  if (edge_angle_diff > max_edge_angle_diff) {
    return std::nullopt;
  }
  if (dtilt > max_tilt_diff) {
    return std::nullopt;
  }

  Armor armor;
  // 板框四角：左灯条外沿给出左上/左下，右灯条外沿给出右上/右下。
  armor.corners = {top_left, top_right, bottom_right, bottom_left};
  if (!isConvexQuadrilateral(armor.corners)) {
    return std::nullopt;
  }
  const double min_armor_area = relaxed ? 8.0 : kMinArmorAreaPx;
  if (armorArea(armor) < min_armor_area) {
    return std::nullopt;
  }
  const double armor_width = 0.5 * (top_width + bottom_width);
  armor.large_armor = armor_width / len > kLargeArmorRatio;

  // 大幅框必须同时符合“左右灯条尺寸接近、端点对齐”的正面大装甲特征。
  // 该检查可排除不同车辆灯条被跨画面组合成超宽装甲板。
  const bool requires_large_armor_check =
      armor.large_armor || dist / len > kLargeArmorRatio;
  if (requires_large_armor_check) {
    const double bar_width_ratio =
        std::max(left->width, right->width) /
        std::max(std::min(left->width, right->width), 1e-6);
    if (lenRatio > kLargeArmorMaxLenRatio ||
        bar_width_ratio > kLargeArmorMaxBarWidthRatio ||
        endpoint_y_error > kLargeArmorMaxEndpointYDiff * len) {
      return std::nullopt;
    }
  }
  // 综合配对几何与两条灯条自身质量计算置信度。
  const double confLen = std::clamp(
      1.0 - (lenRatio - 1.0) / (max_length_ratio - 1.0), 0.0, 1.0);
  const double confTilt = 1.0 - 0.5 * (dtilt / max_tilt_diff);
  const double confEndpoint = std::clamp(
      1.0 - endpoint_y_error / std::max(max_endpoint_diff * len, 1e-6),
      0.0, 1.0);
  const double confWidth = std::clamp(
      1.0 - (width_ratio - 1.0) / (max_width_ratio - 1.0), 0.0, 1.0);
  const double confParallel = std::clamp(
      1.0 - edge_angle_diff / max_edge_angle_diff, 0.0, 1.0);
  const double bar_quality =
      std::sqrt(left->quality * right->quality);
  armor.confidence = std::clamp(
      0.80 * (0.20 * confLen + 0.20 * confTilt + 0.25 * confEndpoint +
              0.20 * confWidth + 0.15 * confParallel) +
          0.20 * bar_quality,
      0.0, 1.0);
  return armor;
}
}  // namespace

std::vector<Armor> detectArmorsInRegion(
    const cv::Mat& image, const cv::Rect& requested_region, bool relaxed,
    const DetectionHints* hints,
    DetectionDiagnostics* diagnostics) {
  if (image.empty()) return {};
  const cv::Rect image_bounds(0, 0, image.cols, image.rows);
  const cv::Rect region = requested_region & image_bounds;
  if (region.width <= 1 || region.height <= 1) return {};
  cv::Mat view = image(region);

  // ---- 1. 蓝色 + 高亮 → 灯条候选掩码 ----
  cv::Mat hsv;  //HSV颜色空间 色相，饱和度，亮度
  cv::cvtColor(view, hsv, cv::COLOR_BGR2HSV);
  cv::Mat gray;
  cv::cvtColor(view, gray, cv::COLOR_BGR2GRAY);
  // cv::COLOR_BGR2HSV 转换模式
  // cv::cvtColor() 转换颜色空间函数

  cv::Mat blue, bright, mask;  // mask 存两者交集
  cv::inRange(hsv, cv::Scalar(kBlueHueLow, kBlueSatLow, kBlueValLow),
              cv::Scalar(kBlueHueHigh, 255, 255), blue);
  const int brightness_threshold =
      adaptiveBrightnessThreshold(hsv, blue);
  cv::inRange(hsv, cv::Scalar(0, 0, brightness_threshold),
              cv::Scalar(179, 255, 255), bright);
  // cv::inRange() 用于提取特定颜色范围
  // cv::inRange(输入图像，下限Scalar{H，S，V下限}，上限Scalar{H，S，V上限}，输出图像);
  cv::bitwise_and(blue, bright, mask);
  // cv::bitwise_and() 求交集  cv::bitwise_or() 求并集

  // ---- 2. 形态学清理：纵向连接断裂，同时保留窄灯条 ----
  const cv::Mat close_kernel =
      cv::getStructuringElement(cv::MORPH_RECT, cv::Size(1, 5));
  const cv::Mat open_kernel =
      cv::getStructuringElement(cv::MORPH_RECT, cv::Size(1, 3));
  cv::morphologyEx(mask, mask, cv::MORPH_CLOSE, close_kernel);
  cv::morphologyEx(mask, mask, cv::MORPH_OPEN, open_kernel);

  // ---- 3. 提取灯条 ----
  std::vector<std::vector<cv::Point>> contours;
  cv::findContours(mask, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);

  std::vector<LightBar> bars;
  bars.reserve(contours.size());  // reserve 为数组预分配内存
  
  for (const auto& c : contours) {
    const double min_lightbar_area =
        relaxed ? 3.0 : kMinLightBarAreaPx;
    if (cv::contourArea(c) < min_lightbar_area) {
      continue;
    }
    LightBar bar = makeLightBar(c, gray);
    if (bar.length < 1.0) {
      continue;
    }
    if (bar.length / bar.width < (relaxed ? 1.7 : kMinBarAspect)) {
      continue;
    }
    if (std::abs(bar.tilt_deg) >
        (relaxed ? 38.0 : kMaxBarTiltDeg)) {
      continue;
    }
    if (isThickBar(bar) &&
        bar.rectangularity <
            (relaxed ? 0.35 : kThickBarMinRectangularity)) {
      continue;
    }
    bars.push_back(bar);
  }

  // ---- 4. 配对成板（按质量贪心，每条灯条最多用一次）----
  struct Pair {
    int i, j;
    double score;
    Armor armor;
    ArmorDetectionRole role;
  };
  struct PairIndex {
    int i;
    int j;
    ArmorDetectionRole role;
  };
  
  std::vector<Pair> pairs;
  std::vector<PairIndex> pair_indices;
  bool has_current_hypothesis = false;
  if (!relaxed || !hints || !hints->current_armor.valid) {
    for (int i = 0; i < static_cast<int>(bars.size()); ++i) {
      for (int j = i + 1; j < static_cast<int>(bars.size()); ++j) {
        pair_indices.push_back(
            {i, j, ArmorDetectionRole::kUnknown});
      }
    }
  } else {
    const auto& roles = hints->current_armor;
    const cv::Point2f expected_left(
        roles.left_center.x - static_cast<float>(region.x),
        roles.left_center.y - static_cast<float>(region.y));
    const cv::Point2f expected_right(
        roles.right_center.x - static_cast<float>(region.x),
        roles.right_center.y - static_cast<float>(region.y));
    const float expected_spacing =
        std::max(roles.pair_spacing, 1.0F);
    const float max_center_shift =
        std::max(0.80F * expected_spacing, 25.0F);

    const auto matchRole = [&](const cv::Point2f& expected_center,
                               float expected_length,
                               int excluded) {
      int best_index = -1;
      float best_cost = std::numeric_limits<float>::infinity();
      const float vertical_limit =
          std::max(0.90F * expected_length, 12.0F);
      for (int index = 0; index < static_cast<int>(bars.size()); ++index) {
        if (index == excluded) continue;
        const auto& bar = bars[index];
        const float dx = std::abs(bar.center.x - expected_center.x);
        const float dy = std::abs(bar.center.y - expected_center.y);
        if (dx > max_center_shift || dy > vertical_limit) continue;
        const float length_ratio =
            std::max(static_cast<float>(bar.length), expected_length) /
            std::max(std::min(static_cast<float>(bar.length),
                              expected_length),
                     1.0F);
        if (length_ratio > 2.5F) continue;
        const float cost =
            dx / max_center_shift + dy / vertical_limit +
            0.5F * (length_ratio - 1.0F);
        if (cost < best_cost) {
          best_cost = cost;
          best_index = index;
        }
      }
      return best_index;
    };

    const int left_index = matchRole(
        expected_left, roles.left_length, -1);
    const int right_index = matchRole(
        expected_right, roles.right_length, left_index);
    if (left_index >= 0 && right_index >= 0) {
      pair_indices.push_back(
          {left_index, right_index,
           ArmorDetectionRole::kCurrentArmor});
      has_current_hypothesis = true;
    }

    const float left_reference =
        left_index >= 0 ? bars[left_index].center.x : expected_left.x;
    const float right_reference =
        right_index >= 0 ? bars[right_index].center.x : expected_right.x;
    std::vector<int> left_outer;
    std::vector<int> right_outer;
    for (int index = 0; index < static_cast<int>(bars.size()); ++index) {
      if (index == left_index || index == right_index) continue;
      if (bars[index].quality < 0.45F) continue;
      const float min_outer_length =
          0.35F * 0.5F *
          (roles.left_length + roles.right_length);
      if (bars[index].length < min_outer_length) continue;
      if (bars[index].center.x <
          left_reference - 0.10F * expected_spacing) {
        left_outer.push_back(index);
      } else if (bars[index].center.x >
                 right_reference + 0.10F * expected_spacing) {
        right_outer.push_back(index);
      }
    }

    bool next_pair_used_history = false;
    const auto appendBestOuterPair = [&](const std::vector<int>& outer,
                                         int side) {
      if (outer.size() < 2) return false;
      float best_error = std::numeric_limits<float>::infinity();
      PairIndex best_pair{-1, -1, ArmorDetectionRole::kNextArmor};
      int anchor_index = -1;
      if (hints->next_anchor.valid &&
          hints->next_anchor.side == side) {
        const cv::Point2f expected_anchor(
            hints->next_anchor.center.x -
                static_cast<float>(region.x),
            hints->next_anchor.center.y -
                static_cast<float>(region.y));
        float anchor_cost = std::numeric_limits<float>::infinity();
        for (int index : outer) {
          const cv::Point2f delta =
              bars[index].center - expected_anchor;
          const float cost =
              std::abs(delta.x) + std::abs(delta.y);
          if (cost < anchor_cost) {
            anchor_cost = cost;
            anchor_index = index;
          }
        }
      }

      const auto considerPair = [&](int first, int second) {
          if (first > second) std::swap(first, second);
          const float spacing =
              std::abs(bars[second].center.x -
                       bars[first].center.x);
          const float average_length =
              0.5F * (bars[second].length +
                      bars[first].length);
          const float spacing_ratio =
              spacing / std::max(average_length, 1.0F);
          if (spacing_ratio < 0.50F || spacing_ratio > 5.0F) {
            return;
          }
          const float error = std::abs(spacing - expected_spacing);
          if (error < best_error) {
            best_error = error;
            best_pair = {first, second,
                         ArmorDetectionRole::kNextArmor};
          }
      };

      if (anchor_index >= 0) {
        for (int index : outer) {
          if (index == anchor_index) continue;
          considerPair(anchor_index, index);
        }
      } else {
        for (std::size_t i = 0; i < outer.size(); ++i) {
          for (std::size_t j = i + 1; j < outer.size(); ++j) {
            considerPair(outer[i], outer[j]);
          }
        }
      }
      if (best_pair.i < 0) return false;
      pair_indices.push_back(best_pair);
      if (anchor_index >= 0) next_pair_used_history = true;
      return true;
    };

    const bool left_next_pair = appendBestOuterPair(left_outer, -1);
    const bool right_next_pair = appendBestOuterPair(right_outer, 1);
    if (diagnostics) {
      diagnostics->local_next_pair_from_history = next_pair_used_history;
    }
    const std::size_t outer_count =
        left_outer.size() + right_outer.size();
    if (!left_next_pair && !right_next_pair && outer_count > 0) {
      const auto& outer_bars =
          left_outer.empty() ? right_outer : left_outer;
      if (diagnostics && outer_bars.size() == 1) {
        const auto& anchor = bars[outer_bars.front()];
        diagnostics->next_anchor_observed = true;
        diagnostics->next_anchor_center =
            anchor.center +
            cv::Point2f(static_cast<float>(region.x),
                        static_cast<float>(region.y));
        diagnostics->next_anchor_length =
            static_cast<float>(anchor.length);
        diagnostics->next_anchor_side =
            left_outer.empty() ? 1 : -1;
      }
    }
  }

  bool current_pair_accepted = false;
  for (const auto& pair_indices_entry : pair_indices) {
      if (pair_indices_entry.role == ArmorDetectionRole::kNextArmor &&
          has_current_hypothesis && !current_pair_accepted) {
        continue;
      }
      const int i = pair_indices_entry.i;
      const int j = pair_indices_entry.j;
      auto armor = tryPair(bars[i], bars[j], relaxed);
      if (!armor) continue;
      if (hasInterveningBar(bars, i, j)) {
        continue;
      }
      for (auto& corner : armor->corners) {
        corner.x += static_cast<float>(region.x);
        corner.y += static_cast<float>(region.y);
      }
      PatternScore pattern;
      if (!relaxed) {
        pattern = armorInteriorPatternScore(image, *armor);
      }
      const double pattern_score = pattern.score;
      const LightBar* left = &bars[i];
      const LightBar* right = &bars[j];
      if (left->center.x > right->center.x) std::swap(left, right);
      const double average_length =
          0.5 * (left->length + right->length);
      const double armor_width =
          0.5 * (cv::norm(armor->corners[1] - armor->corners[0]) +
                 cv::norm(armor->corners[2] - armor->corners[3]));
      const double aspect_ratio =
          armor_width / std::max(average_length, 1e-6);
      const double length_ratio =
          std::max(left->length, right->length) /
          std::max(std::min(left->length, right->length), 1e-6);
      const double center_height_ratio =
          std::abs(left->center.y - right->center.y) /
          std::max(average_length, 1e-6);
      const double distance_ratio =
          (right->center.x - left->center.x) /
          std::max(average_length, 1e-6);
      const double aspect_shape_score =
          std::max(triangularSizeScore(aspect_ratio, 2.45, 0.85),
                   triangularSizeScore(aspect_ratio, 4.18, 0.90));
      const double distance_shape_score =
          std::max(triangularSizeScore(distance_ratio, 2.10, 0.75),
                   triangularSizeScore(distance_ratio, 3.80, 0.80));
      armor->geometric_confidence = armor->confidence;
      armor->shape_score =
          0.65 * aspect_shape_score + 0.35 * distance_shape_score;
      if (armor->shape_score < kShapePenaltyStart) {
        const double shape_factor =
            kExtremeShapeFactor +
            (1.0 - kExtremeShapeFactor) *
                armor->shape_score / kShapePenaltyStart;
        armor->confidence *= shape_factor;
      }
      if (!relaxed) {
        if (pattern_score >= 0.0) {
          armor->confidence =
              std::clamp(armor->confidence + 0.15 * pattern_score,
                         0.0, 1.0);
        } else {
          armor->confidence =
              std::clamp(armor->confidence + 0.20 * pattern_score,
                         0.0, 1.0);
        }
        armor->confidence =
            std::clamp(armor->confidence - pattern.blue_penalty, 0.0, 1.0);
        armor->pattern_score = pattern.score;
        armor->pattern_bright_fraction = pattern.bright_fraction;
        armor->pattern_component_fraction =
            pattern.component_fraction;
        armor->pattern_center_score = pattern.center_score;
        armor->pattern_contrast = pattern.contrast;
        armor->pattern_central_mean = pattern.central_mean;
        armor->pattern_central_max = pattern.central_max;
        armor->pattern_otsu_threshold = pattern.otsu_threshold;
        armor->pattern_bright_threshold = pattern.bright_threshold;
        armor->pattern_bright_pixels = pattern.bright_pixels;
        armor->pattern_saturated_bright_pixels =
            pattern.saturated_bright_pixels;
        armor->pattern_gray_above_threshold =
            pattern.gray_above_threshold;
        armor->pattern_center_gray = pattern.center_gray;
        armor->pattern_saturated_hue_mean_deg =
            pattern.saturated_hue_mean_deg;
        armor->pattern_saturated_blue_pixels =
            pattern.saturated_blue_pixels;
        armor->pattern_saturated_green_pixels =
            pattern.saturated_green_pixels;
        armor->pattern_saturated_red_pixels =
            pattern.saturated_red_pixels;
        armor->pattern_saturated_magenta_pixels =
            pattern.saturated_magenta_pixels;
        armor->pattern_saturated_component_fraction =
            pattern.saturated_component_fraction;
        armor->pattern_saturated_component_dx =
            pattern.saturated_component_dx;
        armor->pattern_saturated_component_dy =
            pattern.saturated_component_dy;
        armor->pattern_saturated_component_at_center =
            pattern.saturated_component_at_center;
        armor->pattern_size_reliability = pattern.size_reliability;
        armor->pattern_blue_fraction = pattern.blue_fraction;
      }
      armor->source = relaxed ? ArmorDetectionSource::kLocalRelaxed
                              : ArmorDetectionSource::kGlobalStrict;
      armor->role = pair_indices_entry.role;
      if (relaxed) {
        const double length_penalty =
            std::clamp((length_ratio - kMaxLenRatio) /
                           (3.0 - kMaxLenRatio),
                       0.0, 1.0) *
            0.08;
        const double height_penalty =
            std::clamp((center_height_ratio - kMaxCenterYDiff) /
                           (1.05 - kMaxCenterYDiff),
                       0.0, 1.0) *
            0.08;
        armor->confidence =
            std::clamp(armor->confidence - length_penalty -
                           height_penalty,
                       0.0, 1.0);
      }
      pairs.push_back(
          {i, j, armor->confidence, *armor,
           pair_indices_entry.role});
      if (pair_indices_entry.role ==
          ArmorDetectionRole::kCurrentArmor) {
        current_pair_accepted = true;
        if (diagnostics) ++diagnostics->local_current_pair_accepted;
      } else if (pair_indices_entry.role ==
                 ArmorDetectionRole::kNextArmor) {
        if (relaxed && diagnostics) {
          ++diagnostics->local_next_pair_accepted;
        }
      }
  }
  std::sort(pairs.begin(), pairs.end(),
            [](const Pair& a, const Pair& b) { return a.score > b.score; });

  std::vector<Armor> armors;
  std::vector<bool> used(bars.size(), false);
  for (const auto& p : pairs) {
    if (used[p.i] || used[p.j]) continue;  // 链式赋值
    used[p.i] = used[p.j] = true;
    armors.push_back(p.armor);
  }

  // 贪婪结果按置信度降序产生，再删除严重重叠的重复装甲板。
  std::vector<Armor> filtered_armors;
  filtered_armors.reserve(armors.size());
  for (const auto& armor : armors) {
    bool duplicate = false;
    for (const auto& kept : filtered_armors) {
      if (armorOverlapRatio(armor, kept) > kArmorNmsOverlap) {
        duplicate = true;
        break;
      }
    }
    if (!duplicate) filtered_armors.push_back(armor);
  }
  armors = std::move(filtered_armors);
  return armors;
}

std::vector<Armor> lesson03_detection(
    const cv::Mat& image, DetectionDiagnostics* diagnostics,
    const DetectionHints& hints) {
  if (diagnostics) *diagnostics = DetectionDiagnostics{};
  if (image.empty()) return {};

  const cv::Rect full_region(0, 0, image.cols, image.rows);
  const auto detectGlobal = [&]() {
    auto armors = detectArmorsInRegion(
        image, full_region, false, nullptr, diagnostics);
    if (diagnostics) {
      diagnostics->global_detection_ran = true;
      diagnostics->global_armors = armors.size();
    }
    return armors;
  };

  cv::Rect local_region;
  if (hints.local_roi) {
    local_region = *hints.local_roi & full_region;
  }
  const double local_area_ratio =
      static_cast<double>(std::max(local_region.area(), 0)) /
      std::max(full_region.area(), 1);
  const bool has_local_region =
      local_region.width > 1 && local_region.height > 1 &&
      local_area_ratio <= 0.95;

  std::vector<Armor> local_armors;
  if (has_local_region) {
    if (diagnostics) {
      diagnostics->local_detection_ran = true;
    }
    local_armors = detectArmorsInRegion(
        image, local_region, true, &hints, diagnostics);
    if (diagnostics) diagnostics->local_armors = local_armors.size();
  }

  const bool fallback_due =
      has_local_region && local_armors.empty() &&
      hints.fallback_global_on_local_miss;
  const bool need_global =
      !has_local_region || hints.run_global_strict || fallback_due;
  if (!need_global) {
    return local_armors;
  }

  auto global_armors = detectGlobal();
  auto armors = global_armors;
  for (const auto& candidate : local_armors) {
    bool duplicate = false;
    for (const auto& kept : global_armors) {
      if (armorOverlapRatio(candidate, kept) > kArmorNmsOverlap) {
        duplicate = true;
        break;
      }
    }
    if (!duplicate) armors.push_back(candidate);
  }
  std::sort(armors.begin(), armors.end(),
            [](const Armor& a, const Armor& b) {
              return a.confidence > b.confidence;
            });
  return armors;
}
}  // namespace training
