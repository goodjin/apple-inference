// compiler/json.hpp —— F 阶段编译层的最小 JSON 解析器与写出器（卡 F03.plan.01）。
//
// 权威设计：docs/engine/design/F-engine.md v2.3 §4.1（Plan 用 JSON，解析器
// 只给 F03 用，不引入第三方库；嵌套深度上限 64）。
//
// 范围：
//   - 解析：object / array / string / number / bool / null，支持 UTF-8 与
//     \uXXXX（含代理对）转义；拒绝非法语法、尾随垃圾、嵌套超过 maxDepth。
//   - 写出：确定性（object 字段按插入顺序输出；number 用 17 位有效数字保证
//     往返精确；不输出 inf/nan）。pretty=true 时只对含嵌套结构的 object /
//     array 换行缩进，纯标量数组与纯标量 object 保持一行。
//
// 本模块纯 C++20，不依赖 runtime/。
#ifndef COMPILER_JSON_HPP
#define COMPILER_JSON_HPP

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace compiler {
namespace json {

struct Value {
    enum class Type { Null, Bool, Number, String, Array, Object };

    Type type = Type::Null;
    bool boolValue = false;
    bool isInteger = false;     // Number 且无小数点/指数（整数在 intValue）
    std::int64_t intValue = 0;  // isInteger=true 时有效
    double numberValue = 0.0;   // Number 的双精度值（整数也填）
    std::string stringValue;
    std::vector<Value> arrayValue;
    std::vector<std::pair<std::string, Value>> objectValue;

    static Value null();
    static Value boolean(bool b);
    static Value integer(std::int64_t v);
    static Value number(double v);
    static Value string(std::string s);
    static Value array();
    static Value object();

    bool isNull() const { return type == Type::Null; }
    bool isBool() const { return type == Type::Bool; }
    bool isNumber() const { return type == Type::Number; }
    bool isString() const { return type == Type::String; }
    bool isArray() const { return type == Type::Array; }
    bool isObject() const { return type == Type::Object; }

    // object 字段查找；非 object 或字段不存在返回 nullptr。
    const Value* find(std::string_view key) const;
    // 向 object 追加字段（保持插入顺序；同名重复由调用方避免）。
    void set(std::string key, Value value);
    // 向 array 追加元素。
    void push(Value value);
};

struct ParseStatus {
    bool ok = true;
    std::string message;
    std::size_t offset = 0;  // 出错字节偏移（0 起）
};

// 解析一份 JSON 文档。成功时 *out 被填充；失败时 ok=false 且 message/offset
// 指向第一个错误。嵌套（object/array 层数）超过 maxDepth 即拒绝。
ParseStatus parse(std::string_view text, Value* out, int maxDepth = 64);

// 确定性序列化。pretty=false 输出紧凑单行；pretty=true 输出带缩进文本。
std::string serialize(const Value& value, bool pretty = false);

}  // namespace json
}  // namespace compiler

#endif  // COMPILER_JSON_HPP
