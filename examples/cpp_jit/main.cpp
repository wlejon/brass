#include <brass/brass.hpp>
#include <brass/embedding/embedding.hpp>
#include <iostream>

int main() {
    brass::Module mod("cpp_jit_example");
    brass::Function* fn = mod.create_function("mul_add", brass::Type::i64(),
        { brass::Type::i64(), brass::Type::i64(), brass::Type::i64() });

    brass::Builder b(*fn);
    brass::BasicBlock* entry = b.append_block("entry");
    b.position_at_end(entry);
    brass::Value* a = b.add_block_param(entry, brass::Type::i64());
    brass::Value* x = b.add_block_param(entry, brass::Type::i64());
    brass::Value* c = b.add_block_param(entry, brass::Type::i64());
    b.build_ret(b.build_add(b.build_mul(a, x), c));

    brass::HostEngine engine;
    auto compiled = engine.compile(mod);
    if (!compiled) {
        std::cerr << "Compilation failed\n";
        return 1;
    }

    using MulAddFn = int64_t (*)(int64_t, int64_t, int64_t);
    auto mul_add = compiled->get_function_ptr<MulAddFn>("mul_add");
    int64_t out = mul_add(6, 7, 3);
    std::cout << "mul_add(6, 7, 3) = " << out << "\n";
    return (out == 45) ? 0 : 1;
}
