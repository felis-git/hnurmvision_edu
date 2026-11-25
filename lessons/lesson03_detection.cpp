#include "lessons.hpp"

#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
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
constexpr double kMinBarArea = 20.0;       // 灯条最小面积（px²），滤噪
constexpr double kMinBarAspect = 2.0;      // 灯条长/宽最小比（细长条状）
constexpr double kMaxBarTiltDeg = 30.0;    // 灯条相对竖直的最大倾角
constexpr double kThickBarMinLengthPx = 40.0;       // 粗灯条判定最小长度
constexpr double kThickBarMinAverageWidthPx = 4.5;  // 平均厚度阈值
constexpr double kThickBarMinRectangularity = 0.40; // 粗灯条最小填充度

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

// 调试开关：置 true 后克隆图像并画出灯条/板框，便于标定阈值；交付前改回 false。
constexpr bool kDebugDraw = true;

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
std::optional<Armor> tryPair(const LightBar& a, const LightBar& b) {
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

  if (lenRatio > kMaxLenRatio) {
    return std::nullopt;
  }
  if (dy > kMaxCenterYDiff * len) {
    return std::nullopt;
  }
  if (dist < kMinPairDist * len || dist > kMaxPairDist * len) {
    return std::nullopt;
  }
  if (min_width < kMinPairDist * len || max_width > kMaxPairDist * len) {
    return std::nullopt;
  }
  if (width_ratio > kMaxArmorWidthRatio) {
    return std::nullopt;
  }
  if (endpoint_y_error > kMaxEndpointYDiff * len) {
    return std::nullopt;
  }
  if (edge_angle_diff > kMaxEdgeAngleDiffDeg) {
    return std::nullopt;
  }
  const double max_tilt_diff =
      distance_ratio >= kParallelStrictMinDistRatio
          ? kMaxParallelTiltDiffDeg
          : kMaxTiltDiffDeg;
  if (dtilt > max_tilt_diff) {
    return std::nullopt;
  }

  Armor armor;
  // 板框四角：左灯条外沿给出左上/左下，右灯条外沿给出右上/右下。
  armor.corners = {top_left, top_right, bottom_right, bottom_left};
  if (!isConvexQuadrilateral(armor.corners)) {
    return std::nullopt;
  }
  if (armorArea(armor) < kMinBarArea) {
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
  // 编号识别（OCR/模板匹配）留作扩展；认不出按约定填 -1。
  armor.class_id = -1;

  // 综合配对几何与两条灯条自身质量计算置信度。
  const double confLen = 1.0 - (lenRatio - 1.0) / (kMaxLenRatio - 1.0);
  const double confTilt = 1.0 - 0.5 * (dtilt / max_tilt_diff);
  const double confEndpoint =
      1.0 - endpoint_y_error / std::max(kMaxEndpointYDiff * len, 1e-6);
  const double confWidth =
      1.0 - (width_ratio - 1.0) / (kMaxArmorWidthRatio - 1.0);
  const double confParallel =
      1.0 - edge_angle_diff / kMaxEdgeAngleDiffDeg;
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

std::vector<Armor> lesson03_detection(const cv::Mat& image) {
  if (image.empty()) return {};

  // ---- 1. 蓝色 + 高亮 → 灯条候选掩码 ----
  cv::Mat hsv;  //HSV颜色空间 色相，饱和度，亮度
  cv::cvtColor(image, hsv, cv::COLOR_BGR2HSV);  
  cv::Mat gray;
  cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);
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
    if (cv::contourArea(c) < kMinBarArea) continue;  // cv::contourArea 计算轮廓面积 
    LightBar bar = makeLightBar(c, gray);
    if (bar.length < 1.0) continue;
    if (bar.length / bar.width < kMinBarAspect) continue;
    if (std::abs(bar.tilt_deg) > kMaxBarTiltDeg) continue;
    const bool is_thick_bar =
        bar.rect_length >= kThickBarMinLengthPx &&
        bar.average_width >= kThickBarMinAverageWidthPx;
    if (is_thick_bar &&
        bar.rectangularity < kThickBarMinRectangularity) {
      continue;
    }
    bars.push_back(bar);
  }

  // ---- 4. 配对成板（按质量贪心，每条灯条最多用一次）----
  struct Pair {
    int i, j;
    double score;
    Armor armor;
  };
  
  std::vector<Pair> pairs;
  for (int i = 0; i < static_cast<int>(bars.size()); ++i) {  //i++会备份旧值
    for (int j = i + 1; j < static_cast<int>(bars.size()); ++j) {
  // bars.size()返回类型为 无符号整数 size_t
  // static_cast<int>() 将其强制转换为 有符号整数 int（新式“静态类型转换“）
  // 相比于旧式 (int)bars.size() 更安全
      auto armor = tryPair(bars[i], bars[j]);
      if (!armor) continue;
      if (hasInterveningBar(bars, i, j)) continue;
      pairs.push_back({i, j, armor->confidence, *armor});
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

  // ---- 5. 调试显示（默认关闭）----
  if (kDebugDraw) {
    static int frame = 0;
    if (++frame % 30 == 0) {  // 每一张图片就是一帧
      std::cerr << "[lesson03] bars=" << bars.size() << " armors=" << armors.size()
                << std::endl;
    }
    cv::Mat vis = image.clone();
    for (const auto& b : bars) {
      std::vector<cv::Point> poly = {b.tl, b.tr, b.br, b.bl};
      cv::polylines(vis, poly, true, cv::Scalar(0, 255, 255), 1);  // 灯条：黄色
    }
    for (const auto& a : armors) {
      std::vector<cv::Point> poly(a.corners.begin(), a.corners.end());
      cv::polylines(vis, poly, true, cv::Scalar(0, 255, 0), 2);    // 板框：绿色
      // 绘制多边形轮廓 cv::polylines(画板，路径点（容器，按填入顺序连线），是否闭合，颜色（BGR格式），线条粗细（1或2）)；
    }
    cv::imshow("lesson03_debug", vis);  
    // 弹出窗口，显示图像 cv::imshow(“窗口名字”，显示图像)；
    cv::waitKey(1);
    // 带键盘监听功能的短暂延时函数 单位 ms
  }

  return armors;
}
}  // namespace training
