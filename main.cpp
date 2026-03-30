#include <opencv2/opencv.hpp>
#include <iostream>
#include <string>
#include <sys/socket.h>
#include <arpa/inet.h>
#include <unistd.h>
#include <fcntl.h>
#include <chrono>
#include <thread>

int main() {
    // Set the outbound socket to send data to Python
    int sock_out = socket(AF_INET, SOCK_DGRAM, 0);
    struct sockaddr_in py_addr;
    py_addr.sin_family = AF_INET;
    py_addr.sin_port = htons(5000);
    inet_pton(AF_INET, "127.0.0.1", &py_addr.sin_addr);

    // Set the inbound socket
    int sock_in = socket(AF_INET, SOCK_DGRAM, 0);
    struct sockaddr_in cpp_addr;
    cpp_addr.sin_family = AF_INET;
    cpp_addr.sin_addr.s_addr = INADDR_ANY;
    cpp_addr.sin_port = htons(5001);
    bind(sock_in, (struct sockaddr*)&cpp_addr, sizeof(cpp_addr));
    
    // Set the inbound socket to non-blocking mode
    fcntl(sock_in, F_SETFL, O_NONBLOCK);

    // Setup OpenCV Video Capture and Face Detector
    cv::CascadeClassifier face_cascade;
    if (!face_cascade.load("haarcascade_frontalface_default.xml")) return -1;
    cv::VideoCapture cap(0);
    if (!cap.isOpened()) return -1;

    cv::Mat frame, gray_frame;
    std::string current_status = "Waiting for AI...";
    std::string current_confidence = "0%";

    while (true) {
        cap.read(frame);
        if (frame.empty()) break;

        cv::Mat small_frame;
        cv::resize(frame, small_frame, cv::Size(854, 480));

        // Check for incoming messages from Python (non-blocking)
        char buffer[256];
        int n = recvfrom(sock_in, buffer, 255, 0, NULL, NULL);
        if (n > 0) {
            buffer[n] = '\0';
            std::string msg(buffer);
            size_t delim = msg.find('|');
            if (delim != std::string::npos) {
                current_status = msg.substr(0, delim);
                current_confidence = msg.substr(delim + 1) + "%";
            }
        }

        // Detect Face anf send to python
        cv::cvtColor(small_frame, gray_frame, cv::COLOR_BGR2GRAY);
        std::vector<cv::Rect> faces;
        face_cascade.detectMultiScale(gray_frame, faces, 1.1, 4);

        if (!faces.empty()) {
            cv::Rect face = faces[0]; 
            int cX = face.x + (face.width / 2);
            int cY = face.y + (face.height / 2);

            std::string payload = std::to_string(cX) + "," + std::to_string(cY) + "," + 
                                  std::to_string(face.width) + "," + std::to_string(face.height);
            sendto(sock_out, payload.c_str(), payload.length(), 0, (struct sockaddr*)&py_addr, sizeof(py_addr));
            
            cv::line(small_frame, cv::Point(cX - 20, cY), cv::Point(cX + 20, cY), cv::Scalar(0, 255, 0), 2);
            cv::line(small_frame, cv::Point(cX, cY - 20), cv::Point(cX, cY + 20), cv::Scalar(0, 255, 0), 2);
            
            int l = 20;
            cv::line(small_frame, cv::Point(face.x, face.y), cv::Point(face.x + l, face.y), cv::Scalar(0, 255, 0), 3);
            cv::line(small_frame, cv::Point(face.x, face.y), cv::Point(face.x, face.y + l), cv::Scalar(0, 255, 0), 3);
            cv::line(small_frame, cv::Point(face.x + face.width, face.y), cv::Point(face.x + face.width - l, face.y), cv::Scalar(0, 255, 0), 3);
            cv::line(small_frame, cv::Point(face.x + face.width, face.y), cv::Point(face.x + face.width, face.y + l), cv::Scalar(0, 255, 0), 3);
            cv::line(small_frame, cv::Point(face.x, face.y + face.height), cv::Point(face.x + l, face.y + face.height), cv::Scalar(0, 255, 0), 3);
            cv::line(small_frame, cv::Point(face.x, face.y + face.height), cv::Point(face.x, face.y + face.height - l), cv::Scalar(0, 255, 0), 3);
            cv::line(small_frame, cv::Point(face.x + face.width, face.y + face.height), cv::Point(face.x + face.width - l, face.y + face.height), cv::Scalar(0, 255, 0), 3);
            cv::line(small_frame, cv::Point(face.x + face.width, face.y + face.height), cv::Point(face.x + face.width, face.y + face.height - l), cv::Scalar(0, 255, 0), 3);
        }

        // Draw text with color based on status (Green for Good, Red for Bad)
        cv::Scalar textColor = (current_status.find("Good") != std::string::npos) ? cv::Scalar(0, 255, 0) : cv::Scalar(0, 0, 255);
        
        cv::putText(small_frame, "AI STATUS: " + current_status, cv::Point(20, 40), cv::FONT_HERSHEY_SIMPLEX, 0.8, textColor, 2);
        cv::putText(small_frame, "CONFIDENCE: " + current_confidence, cv::Point(20, 80), cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(255, 255, 0), 2);

        cv::imshow("Ergonomic AI Monitor", small_frame);
        if (cv::waitKey(10) == 'q') break;

        std::this_thread::sleep_for(std::chrono::milliseconds(200));
    }

    close(sock_out);
    close(sock_in);
    return 0;
}