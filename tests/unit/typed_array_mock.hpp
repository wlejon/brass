#pragma once

#include <brass/brass.hpp>
#include <brass/mir/builder.hpp>

namespace brass::test {

// The accesses of a typed array a front end lowers: its header words and its
// elements are different memory, and only the front end knows it, since an
// element at a constant index has the address shape of a header word. It says
// so with alias classes, which is what lets a loop that stores elements keep
// its header reads ahead of it.
constexpr uint8_t kMockHeaderAliasClass = 2;
constexpr uint8_t kMockElementAliasClass = 3;

inline Value* mock_header_load(Builder& b, Value* object, int32_t offset) {
    Value* v = b.build_load(Type::i64(), object, offset);
    v->defining_instruction()->set_alias_class(kMockHeaderAliasClass);
    return v;
}

inline Value* mock_element_load_f64(Builder& b, Value* data, Value* index) {
    Value* v = b.build_load_indexed(Type::f64(), data, index, 8, 0);
    v->defining_instruction()->set_alias_class(kMockElementAliasClass);
    return v;
}

inline void mock_element_store_f64(Builder& b, Value* data, Value* index, Value* value) {
    b.build_store_indexed(Type::f64(), data, index, 8, 0, value)->set_alias_class(kMockElementAliasClass);
}

} // namespace brass::test
