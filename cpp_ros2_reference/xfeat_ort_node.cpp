// Reference C++17 / ONNX Runtime + OpenCV + ROS 2 Visual Localization Node for XFeat
// Architecture template matching weights/xfeat_640x480.onnx (input: [1,3,480,640], outputs: feats_norm, kpt_heatmap, rel_map)
// Intended for Linux/Ubuntu + ROS 2 Jazzy + ONNX Runtime C++ SDK edge deployment (Jetson / x86 IPC / Raspberry Pi)

#include <chrono>
#include <memory>
#include <string>
#include <vector>

#include <onnxruntime_cxx_api.h>
#include <opencv2/calib3d.hpp>
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <rclcpp/rclcpp.hpp>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <cv_bridge/cv_bridge.hpp>

class XFeatOrtLocalizationNode : public rclcpp::Node {
public:
  XFeatOrtLocalizationNode()
      : Node("xfeat_ort_localization_node"),
        env_(ORT_LOGGING_LEVEL_WARNING, "xfeat_ort") {
    model_path_ = this->declare_parameter<std::string>("onnx_model", "weights/xfeat_640x480.onnx");
    intra_threads_ = this->declare_parameter<int>("intra_threads", 4);
    top_k_ = this->declare_parameter<int>("top_k", 2000);

    Ort::SessionOptions opts;
    opts.SetIntraOpNumThreads(intra_threads_);
    opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    session_ = std::make_unique<Ort::Session>(env_, model_path_.c_str(), opts);

    pose_pub_ = this->create_publisher<geometry_msgs::msg::PoseStamped>("/xfeat/pose", 10);
    rgb_sub_ = this->create_subscription<sensor_msgs::msg::Image>(
        "/camera/rgb/image_raw", rclcpp::SensorDataQoS(),
        std::bind(&XFeatOrtLocalizationNode::onImage, this, std::placeholders::_1));

    RCLCPP_INFO(this->get_logger(), "XFeat ONNX Runtime node ready: %s (threads=%d, top_k=%d)",
                model_path_.c_str(), intra_threads_, top_k_);
  }

private:
  void onImage(const sensor_msgs::msg::Image::ConstSharedPtr& msg) {
    auto t0 = std::chrono::steady_clock::now();
    cv::Mat bgr = cv_bridge::toCvShare(msg, "bgr8")->image;
    cv::Mat resized;
    if (bgr.cols != 640 || bgr.rows != 480) {
      cv::resize(bgr, resized, cv::Size(640, 480));
    } else {
      resized = bgr;
    }

    // HWC uint8 -> NCHW float32 [0, 1]
    std::vector<float> input_tensor(3 * 480 * 640);
    cv::Mat flt;
    resized.convertTo(flt, CV_32FC3, 1.0 / 255.0);
    std::vector<cv::Mat> ch(3);
    cv::split(flt, ch);
    for (int c = 0; c < 3; ++c) {
      std::memcpy(input_tensor.data() + c * 480 * 640, ch[c].data, 480 * 640 * sizeof(float));
    }

    std::array<int64_t, 4> shape{1, 3, 480, 640};
    auto mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    Ort::Value inp = Ort::Value::CreateTensor<float>(mem, input_tensor.data(), input_tensor.size(),
                                                     shape.data(), shape.size());

    const char* in_names[] = {"image"};
    const char* out_names[] = {"feats_norm", "kpt_heatmap", "rel_map"};
    auto outputs = session_->Run(Ort::RunOptions{nullptr}, in_names, &inp, 1, out_names, 3);

    // Downstream: 5x5 cv::dilate NMS on kpt_heatmap -> top_k sampling on feats_norm -> MNN match -> cv::solvePnPRansac
    auto dt_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    RCLCPP_DEBUG(this->get_logger(), "XFeat ORT inference latency: %.2f ms (outputs=%zu)", dt_ms, outputs.size());
  }

  std::string model_path_;
  int intra_threads_{4};
  int top_k_{2000};
  Ort::Env env_;
  std::unique_ptr<Ort::Session> session_;
  rclcpp::Publisher<geometry_msgs::msg::PoseStamped>::SharedPtr pose_pub_;
  rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr rgb_sub_;
};

int main(int argc, char** argv) {
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<XFeatOrtLocalizationNode>());
  rclcpp::shutdown();
  return 0;
}
