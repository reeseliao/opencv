//#include "precomp.hpp"
//#include <opencv2/dnn/dnn.hpp>
//
//namespace cv {
//    namespace dnn {
//
//        // 1. 构造函数实现
//        Tokenizer::Tokenizer() {
//            // 将来这里初始化 BPE 数据
//        }
//
//        // 2. 析构函数实现
//        Tokenizer::~Tokenizer() {
//            // 清理内存
//        }
//
//        // 3. read 函数实现 (工厂模式)
//        Ptr<Tokenizer> Tokenizer::read(const String& path) {
//            // 这里将来会写：如果文件名是 .json 就加载 HuggingFace，如果是 .model 就加载 LLaMA
//            // 现在先返回一个空对象占位
//            return makePtr<Tokenizer>();
//        }
//
//        // 4. encode 函数实现
//        std::vector<int> Tokenizer::encode(const String& text) {
//            // 这里将来会调用你的 BPE 算法！
//            // 现在先返回一个假数据：[1, 2, 3]
//            std::vector<int> dummy_output;
//            dummy_output.push_back(1);
//            dummy_output.push_back(2);
//            dummy_output.push_back(3);
//            return dummy_output;
//        }
//
//        // 5. decode 函数实现
//        String Tokenizer::decode(const std::vector<int>& ids) {
//            return "Not implemented yet";
//        }
//
//    } // namespace dnn
//} // namespace cv
#include "precomp.hpp"
#include <opencv2/dnn/dnn.hpp>
#include <opencv2/core/persistence.hpp> // 引入 FileStorage
#include <fstream>  // 👈 新增这个，用来读文件
#include <sstream>  // 👈 新增这个，用来切分字符串

namespace cv {
    namespace dnn {

        // 1. 构造函数
        Tokenizer::Tokenizer() {
            // 初始化为空
            // 1. 初始化一个迷你词表 (Vocab)
            // 假设我们读了 vocab.json
            //vocab["u"] = 1;
            //vocab["n"] = 2;
            //vocab["i"] = 3;
            //vocab["f"] = 4;
            //vocab["y"] = 5;
            //vocab["g"] = 6;
            //vocab["un"] = 7;
            //vocab["fi"] = 8; // 故意弄个干扰项
            //vocab["in"] = 9;
            //vocab["ing"] = 10;
            //vocab["fy"] = 11;

            //// 2. 初始化合并规则 (Merges)
            //// 假设我们读了 merges.txt
            //// 格式： "tokenA tokenB" -> 优先级 (数字越小优先级越高)
            //merges["u n"] = 1;   // u+n 最优先
            //merges["i n"] = 2;   // i+n 第二
            //merges["in g"] = 3;  // in+g 第三
            //merges["f y"] = 4;   // f+y 第四
        }

        Tokenizer::~Tokenizer() {
        }

        //// 2. 核心加载逻辑 (Plan B)
        //bool Tokenizer::load(const String& path) {
        //    // 使用 OpenCV 自带的 FileStorage 读取 JSON
        //    FileStorage fs(path, FileStorage::READ);
        //    if (!fs.isOpened())
        //        return false;

        //    // 模拟读取过程：假设 json 里有个 "model" 节点
        //    // 在真实开发中，我们会在这里解析 vocab
        //    // FileNode modelNode = fs["model"];
        //    // if (!modelNode.empty()) { ... }

        //    return true;
        //}

        // 构造函数现在留空，因为我们要动态加载
       /* Tokenizer::Tokenizer() {
        }*/

        // 真正的加载逻辑
        bool Tokenizer::load(const String& vocab_path, const String& merges_path) {
            // 1. 读取词表 (vocab)
            std::ifstream vocab_file(vocab_path);
            if (!vocab_file.is_open()) {
                // 如果文件打不开，报错 (这里为了简单先直接 return false)
                return false;
            }

            String line;
            while (std::getline(vocab_file, line)) {
                std::stringstream ss(line);
                String token;
                int id;
                // 解析 "u 1" 这种格式
                if (ss >> token >> id) {
                    vocab[token] = id;
                }
            }
            vocab_file.close();

            // 2. 读取合并规则 (merges)
            std::ifstream merges_file(merges_path);
            if (!merges_file.is_open()) {
                return false;
            }

            while (std::getline(merges_file, line)) {
                std::stringstream ss(line);
                String tokenA, tokenB;
                int rank;
                // 解析 "u n 1" 这种格式
                if (ss >> tokenA >> tokenB >> rank) {
                    String pair = tokenA + " " + tokenB;
                    merges[pair] = rank;
                }
            }
            merges_file.close();

            return true;
        }

        // 假装实现一下单参数的 load，用来骗过编译器的 LNK2019 报错
        bool Tokenizer::load(const String& path) {
            return true;
        }

        // 3. 工厂方法
        Ptr<Tokenizer> Tokenizer::read(const String& path) {
            Ptr<Tokenizer> tok = makePtr<Tokenizer>();
            if (!tok->load(path)) {
                // 如果加载失败，抛出 OpenCV 标准异常
                CV_Error(Error::StsError, "Failed to load tokenizer file: " + path);
            }
            return tok;
        }
        

        // 辅助函数：把字符串切成字符列表
        std::vector<String> split_char(const String& text) {
            std::vector<String> chars;
            for (char c : text) {
                chars.push_back(String(1, c));
            }
            return chars;
        }

        // 核心 Encode 函数
        std::vector<int> Tokenizer::encode(const String& text) {
            if (text.empty()) return {};

            // 1. 先把单词切碎
            std::vector<String> splits = split_char(text);

            // 2. BPE 循环
            while (true) {
                int best_rank = 100000;
                int best_idx = -1;
                String best_pair_str = "";

                // 遍历寻找最优合并对
                for (size_t i = 0; i < splits.size() - 1; i++) {
                    String pair = splits[i] + " " + splits[i + 1];

                    if (merges.find(pair) != merges.end()) {
                        int rank = merges[pair];
                        if (rank < best_rank) {
                            best_rank = rank;
                            best_idx = (int)i; // 强转 int 避免警告
                            best_pair_str = splits[i] + splits[i + 1];
                        }
                    }
                }

                // 如果没找到，跳出循环
                if (best_idx == -1) break;

                // 3. 执行合并
                splits[best_idx] = best_pair_str;
                splits.erase(splits.begin() + best_idx + 1);
            }

            // 4. 查表转 ID
            std::vector<int> ids;
            for (const auto& token : splits) {
                if (vocab.find(token) != vocab.end()) {
                    ids.push_back(vocab[token]);
                }
                else {
                    ids.push_back(0); // UNK
                }
            }
            return ids;
        }
        //// 4. 编码 (还是假数据，但看起来像真的)
        //std::vector<int> Tokenizer::encode(const String& text) {
        //    std::vector<int> ids;
        //    // 假装我们在查表
        //    if (text == "hello") ids.push_back(101);
        //    else ids.push_back(0); // UNK
        //    return ids;
        //}

        // 5. 解码
        String Tokenizer::decode(const std::vector<int>& ids) {
            return "decoded_string_placeholder";
        }

    } // namespace dnn
} // namespace cv
