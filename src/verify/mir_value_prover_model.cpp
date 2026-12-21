#include "mir_value_prover_internal.hpp"

#include <algorithm>
#include <cmath>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace brass::verify::mir_vp_detail {

bool MirValueProver::model_call(const Instruction* call, const std::vector<BVNodeId>& args, BVNodeId cond,
                                BVNodeId& scalar, std::vector<BVNodeId>& lanes) {
    const std::string sym(call->symbol());
    const Type rt = call->type();
    // With the workgroup size known, the thread coordinates are plain bounded
    // integers: a workgroup's size that constant, a thread's place in it
    // below it, a workgroup's place below 65536, a global id below 65536
    // workgroups (no masks of the executor's model, which interval solving
    // cannot narrow).
    if (args.empty() && rt.is_integer() && sym.rfind("ptx_", 0) == 0 &&
        (sym.back() == 'x' || sym.back() == 'y' || sym.back() == 'z')) {
        const uint32_t axis = static_cast<uint32_t>(sym.back() - 'x');
        const uint32_t size = opts_.workgroup_size[axis];
        const std::string base = sym.substr(4, sym.size() - 6);
        const char* name = base == "tid" ? "local_id" : base == "ctaid" ? "workgroup_id"
                         : (base == "global_tid" || base == "global_id") ? "global_id" : nullptr;
        if (size > 0 && (base == "ntid" || name)) {
            const uint32_t w = type_bv_width(rt);
            if (base == "ntid") {
                scalar = ctx_.make_const(size, w);
                return true;
            }
            const std::string label = std::string(name) + "." + sym.back();
            auto it = coords_.find(label);
            if (it == coords_.end()) {
                MirInputRef r;
                r.kind = MirInputRef::Kind::Call;
                r.inst = call;
                r.label = label;
                const double hi = base == "tid" ? size - 1.0 : base == "ctaid" ? 65535.0 : 65536.0 * size - 1.0;
                MirInputDomain d{0.0, hi};
                if (opts_.describe_input) opts_.describe_input(r, d);
                it = coords_.emplace(label, new_int(std::move(r), d, w)).first;
            }
            scalar = it->second;
            return true;
        }
    }
    // Thread and grid coordinates: the executor's own bounded model.
    if (sym.rfind("ptx_", 0) == 0 &&
        (sym.find("tid") != std::string::npos || sym.find("ctaid") != std::string::npos ||
         sym.find("lane") != std::string::npos)) {
        return false;
    }
    auto cached = [&](uint32_t count, auto make) -> std::vector<BVNodeId>& {
        // By result type too: a scalar and a vector read at one offset
        // (`u.v.x`, then `u.v`) are different values.
        auto key = std::make_pair(sym + "#" + to_string(rt) + "#" + std::to_string(count), args);
        auto it = call_cache_.find(key);
        if (it != call_cache_.end()) return it->second;
        std::vector<BVNodeId> v;
        for (uint32_t i = 0; i < count; ++i) v.push_back(make(i));
        return call_cache_.emplace(std::move(key), std::move(v)).first->second;
    };
    auto result_ref = [&](uint32_t lane) {
        MirInputRef r;
        r.kind = MirInputRef::Kind::Call;
        r.inst = call;
        r.lane = lane;
        r.label = label_of(call, sym) + (rt.is_vector() ? "[" + std::to_string(lane) + "]" : "");
        return r;
    };

    if (sym == "ptx_u32_to_f32" && args.size() == 1) {
        scalar = ctx_.make_unary(BVOp::SiToFp, ctx_.make_zext(args[0], 32), 32);
        return true;
    }
    if ((sym == "ptx_i32_to_f32" || sym == "i32_to_f32") && args.size() == 1) {
        scalar = ctx_.make_unary(BVOp::SiToFp, args[0], 32);
        return true;
    }
    if ((sym == "ptx_f32_to_u32" || sym == "ptx_f32_to_i32" || sym == "f32_to_i32") && args.size() == 1) {
        const bool is_u = sym == "ptx_f32_to_u32";
        Occ o;
        o.inst = call;
        o.kind = CheckKind::FpToInt;
        o.cond = cond;
        o.ops = {args[0]};
        o.width = 32;
        o.int_width = is_u ? 33 : 32;   // an unsigned 32-bit range is checked as [0, 2^32)
        o.op = sym;
        BVNodeId wide = ctx_.make_unary(BVOp::FpToSi, args[0], 64);
        o.res = ctx_.make_extract(wide, 31, 0);
        add_occ(o);
        scalar = o.res;
        return true;
    }
    if ((sym == "rsqrtf" || sym == "rsqrt" || sym == "ptx_rsqrt") && args.size() == 1) {
        const uint32_t w = ctx_.width(args[0]);
        scalar = ctx_.make_binary(BVOp::FDiv, fconst(1.0, w), ctx_.make_unary(BVOp::FSqrt, args[0], w), w);
        return true;
    }
    if ((sym == "sqrtf" || sym == "ptx_sqrt" || sym == "ptx_sqrt_rn") && args.size() == 1) {
        scalar = ctx_.make_unary(BVOp::FSqrt, args[0], ctx_.width(args[0]));
        return true;
    }
    if ((sym == "ptx_rcp" || sym == "ptx_rcp_approx") && args.size() == 1) {
        const uint32_t w = ctx_.width(args[0]);
        scalar = ctx_.make_binary(BVOp::FDiv, fconst(1.0, w), args[0], w);
        return true;
    }

    const std::string math = math_base_name(sym);
    if (!math.empty() && rt.is_float()) {
        const MathModel* m = nullptr;
        for (const auto& mm : kMathModels) {
            if (math == mm.name) m = &mm;
        }
        if (!m || args.size() < m->arity) return false;
        const uint32_t w = ctx_.width(args[0]);
        auto& v = cached(1, [&](uint32_t) {
            MirInputDomain d{m->lo, m->hi};
            // A monotone function's result lies between its values at the
            // ends of its argument's enclosure (over the input domains), with
            // room for a GPU's approximate math. Arguments outside where it
            // is defined are its NaN / infinity cases, spelled out below.
            const bool inc = math == "exp" || math == "exp2" || math == "log" || math == "log2" ||
                             math == "atan" || math == "tanh" || math == "asin";
            if (m->arity == 1 && (inc || math == "acos")) {
                FloatIcpOptions eo;
                eo.max_boxes = 8;
                eo.timeout_ms = std::min<uint64_t>(opts_.query_timeout_ms, 20);
                eo.int_var_bounds = int_bounds_;
                const FpRange ar = enclose_fp(ctx_, args[0], domain_for(args[0]), eo);
                double lo = ar.lo, hi = ar.hi;
                if (math == "log" || math == "log2") lo = std::max(lo, 0.0);
                if (math == "asin" || math == "acos") {
                    lo = std::max(lo, -1.0);
                    hi = std::min(hi, 1.0);
                }
                if (ar.reachable && std::isfinite(lo) && std::isfinite(hi) && lo <= hi) {
                    double flo = run_math(math, {inc ? lo : hi});
                    double fhi = run_math(math, {inc ? hi : lo});
                    auto widen = [](double y, double dir) { return y + dir * (std::fabs(y) * 1e-3 + 1e-6); };
                    if (std::isfinite(flo)) d.lo = std::max(d.lo, widen(flo, -1.0));
                    if (std::isfinite(fhi)) d.hi = std::min(d.hi, widen(fhi, 1.0));
                    if (math == "exp" || math == "exp2") d.lo = std::max(d.lo, 0.0);
                    if (d.lo > d.hi) d = {m->lo, m->hi};
                }
            }
            BVNodeId var = new_float(result_ref(0), d, w);
            modelled_.push_back({static_cast<uint32_t>(ctx_.nodes()[var].imm), math,
                                 std::vector<BVNodeId>(args.begin(), args.begin() + m->arity), w});
            return var;
        });
        BVNodeId x = args[0];
        BVNodeId nan = ctx_.make_const(w == 32 ? 0x7FC00000ULL : 0x7FF8000000000000ULL, w);
        BVNodeId pinf = fconst(INFINITY, w);
        BVNodeId zero = fconst(0.0, w);
        BVNodeId out = v[0];
        if (math == "asin" || math == "acos") {
            out = ctx_.make_ite(ctx_.make_binary(BVOp::FLe, ctx_.make_unary(BVOp::FAbs, x, w), fconst(1.0, w), 1), out, nan);
        } else if (math == "atan2") {
            BVNodeId both0 = land(ctx_.make_binary(BVOp::FEq, x, zero, 1), ctx_.make_binary(BVOp::FEq, args[1], zero, 1));
            out = ctx_.make_ite(both0, nan, out);
        } else if (math == "exp" || math == "exp2") {
            // IEEE-754 overflow boundary: expf(88.72283935546875f) == +Inf, exp2f(128.0f) == +Inf
            // (and exp(709.782712893384) == +Inf, exp2(1024.0) == +Inf for f64).
            const double lim = (w == 32)
                ? (math == "exp" ? 88.72283935546875 : 128.0)
                : (math == "exp" ? 709.782712893384 : 1024.0);
            out = ctx_.make_ite(ctx_.make_binary(BVOp::FGe, x, fconst(lim, w), 1), pinf, out);
        } else if (math == "log" || math == "log2") {
            out = ctx_.make_ite(ctx_.make_binary(BVOp::FLt, x, zero, 1), nan,
                                ctx_.make_ite(ctx_.make_binary(BVOp::FEq, x, zero, 1), fconst(-INFINITY, w), out));
        } else if (math == "pow") {
            // GLSL: undefined for x < 0, and for x == 0 with y <= 0.
            // Also model overflow to +Inf soundly so pow(x, y) never falsely certifies +Inf / (Inf - Inf).
            const double max_fin = (w == 32) ? 3.4028234663852886e38 : 1.7976931348623157e308;
            FloatIcpOptions eo;
            eo.max_boxes = 8;
            eo.timeout_ms = std::min<uint64_t>(opts_.query_timeout_ms, 20);
            eo.int_var_bounds = int_bounds_;
            const FpRange rx = enclose_fp(ctx_, x, domain_for(x), eo);
            const FpRange ry = enclose_fp(ctx_, args[1], domain_for(args[1]), eo);
            bool always_ovf = false;
            bool may_ovf = true;
            if (rx.reachable && ry.reachable && std::isfinite(rx.lo) && std::isfinite(rx.hi) &&
                std::isfinite(ry.lo) && std::isfinite(ry.hi)) {
                const double pos_lo = rx.lo > 0.0 ? rx.lo : 1e-38;
                if (rx.lo > 1.0 && ry.lo > 0.0 && !(std::pow(rx.lo, ry.lo) < max_fin)) always_ovf = true;
                if (rx.lo > 0.0 && rx.hi < 1.0 && ry.hi < 0.0 && !(std::pow(rx.hi, ry.hi) < max_fin)) always_ovf = true;
                if (always_ovf) {
                    may_ovf = true;
                } else if (rx.hi <= 0.0) {
                    may_ovf = false;
                } else if (rx.lo <= 0.0 && ry.lo < 0.0) {
                    may_ovf = true;
                } else {
                    const double c[4] = {
                        std::pow(pos_lo, ry.lo), std::pow(pos_lo, ry.hi),
                        std::pow(rx.hi, ry.lo),  std::pow(rx.hi, ry.hi)
                    };
                    may_ovf = false;
                    for (double cv : c) {
                        if (!std::isfinite(cv) || cv >= max_fin * 0.999) { may_ovf = true; break; }
                    }
                }
            }
            if (always_ovf) {
                out = pinf;
            } else if (may_ovf) {
                auto down_f = [w](double v) {
                    if (w == 32 && std::isfinite(v)) return static_cast<double>(std::nextafterf(static_cast<float>(v), 0.0f));
                    return v;
                };
                auto up_f = [w](double v) {
                    if (w == 32 && std::isfinite(v)) return static_cast<double>(std::nextafterf(static_cast<float>(v), +INFINITY));
                    return v;
                };
                if (ry.reachable && std::isfinite(ry.lo) && ry.lo == ry.hi && ry.lo > 0.0) {
                    const double xlim = down_f(std::pow(max_fin, 1.0 / ry.lo));
                    out = ctx_.make_ite(ctx_.make_binary(BVOp::FGe, x, fconst(xlim, w), 1), pinf, out);
                } else if (ry.reachable && std::isfinite(ry.lo) && ry.lo == ry.hi && ry.lo < 0.0) {
                    const double xlim = up_f(std::pow(max_fin, 1.0 / ry.lo));
                    BVNodeId ovf_c = land(ctx_.make_binary(BVOp::FGt, x, zero, 1),
                                          ctx_.make_binary(BVOp::FLe, x, fconst(xlim, w), 1));
                    out = ctx_.make_ite(ovf_c, pinf, out);
                } else if (rx.reachable && std::isfinite(rx.lo) && rx.lo == rx.hi && rx.lo > 1.0) {
                    const double ylim = down_f(std::log(max_fin) / std::log(rx.lo));
                    out = ctx_.make_ite(ctx_.make_binary(BVOp::FGe, args[1], fconst(ylim, w), 1), pinf, out);
                } else {
                    BVNodeId ovf_flag = ctx_.make_var("pow_ovf", 1, false);
                    out = ctx_.make_ite(ovf_flag, pinf, out);
                }
            }
            BVNodeId bad = ctx_.make_binary(
                BVOp::Or, ctx_.make_binary(BVOp::FLt, x, zero, 1),
                land(ctx_.make_binary(BVOp::FEq, x, zero, 1), ctx_.make_binary(BVOp::FLe, args[1], zero, 1)), 1);
            out = ctx_.make_ite(bad, nan, out);
        }
        // IEEE-754 / GLSL math functions propagate NaN operands; without this guard,
        // ordered comparisons like `x < 0` are false for NaN and fall through to finite `out`.
        BVNodeId any_nan = is_nan(x);
        for (uint32_t i = 1; i < m->arity; ++i) {
            any_nan = ctx_.make_binary(BVOp::Or, any_nan, is_nan(args[i]), 1);
        }
        scalar = ctx_.make_ite(any_nan, nan, out);
        return true;
    }

    // Fragment-stage values: a screen derivative is the difference of a value
    // between neighbouring pixels (bounded by the derivative domain), and the
    // fragment's own coordinates.
    if (rt.is_float() && (sym.rfind("spirv_dpdx", 0) == 0 || sym.rfind("spirv_dpdy", 0) == 0 ||
                          sym.rfind("spirv_fwidth", 0) == 0)) {
        const bool fwidth = sym.rfind("spirv_fwidth", 0) == 0;
        MirInputDomain d = opts_.derivative;
        if (fwidth) d = {0.0, 2.0 * std::max(std::fabs(d.lo), std::fabs(d.hi))};
        MirInputRef r = result_ref(0);
        r.label = std::string(fwidth ? "fwidth" : sym.rfind("spirv_dpdx", 0) == 0 ? "dpdx" : "dpdy") +
                  (call->result() ? " %" + std::to_string(call->result()->id()) : std::string{});
        if (opts_.describe_input) opts_.describe_input(r, d);
        auto& v = cached(1, [&](uint32_t) { return new_float(r, d, type_bv_width(rt)); });
        scalar = v[0];
        return true;
    }
    if (rt.is_float() && sym.rfind("spirv_frag_coord_", 0) == 0) {
        const char axis = sym.back();
        MirInputDomain d = axis == 'z' ? MirInputDomain{0.0, 1.0}
                         : axis == 'w' ? MirInputDomain{1e-6, 1e6}       // 1 / clip w: positive
                                       : MirInputDomain{0.0, 16384.0};   // pixel centres on screen
        MirInputRef r = result_ref(0);
        r.label = std::string("frag_coord.") + axis;
        if (opts_.describe_input) opts_.describe_input(r, d);
        auto& v = cached(1, [&](uint32_t) { return new_float(r, d, type_bv_width(rt)); });
        scalar = v[0];
        return true;
    }

    // A stage's inputs: (location, desc, lane), named "in<location>.<lane>";
    // a float takes the default float domain, an integer the default int's.
    if (sym == "spirv_stage_in" && !rt.is_void() && !rt.is_vector()) {
        auto& v = cached(1, [&](uint32_t) {
            static const char* kLane[] = {"x", "y", "z", "w"};
            auto const_arg = [&](size_t i) -> int64_t {
                if (i >= args.size()) return -1;
                const BVNode& n = ctx_.nodes()[args[i]];
                return n.op == BVOp::Const ? static_cast<int64_t>(static_cast<int32_t>(n.imm)) : -1;
            };
            const int64_t loc = const_arg(0);
            const int64_t lane = const_arg(2);
            MirInputRef r = result_ref(0);
            r.label = "in" + (loc >= 0 ? std::to_string(loc) : std::string("?")) +
                      (lane >= 0 && lane < 4 ? std::string(".") + kLane[lane] : std::string{});
            r.binding = static_cast<int32_t>(loc);
            r.lane = lane >= 0 ? static_cast<uint32_t>(lane) : 0;
            MirInputDomain d = rt.is_float() ? opts_.default_float : opts_.default_int;
            if (opts_.describe_input) opts_.describe_input(r, d);
            return rt.is_float() ? new_float(std::move(r), d, type_bv_width(rt))
                                 : new_int(std::move(r), d, type_bv_width(rt));
        });
        scalar = v[0];
        return true;
    }
    if ((sym == "spirv_vertex_index" || sym == "spirv_instance_index") && rt.is_integer()) {
        auto& v = cached(1, [&](uint32_t) {
            MirInputRef r = result_ref(0);
            r.label = sym == "spirv_vertex_index" ? "vertex_index" : "instance_index";
            MirInputDomain d{0.0, 16777216.0};
            if (opts_.describe_input) opts_.describe_input(r, d);
            return new_int(std::move(r), d, type_bv_width(rt));
        });
        scalar = v[0];
        return true;
    }

    // Values read through descriptors: buffers and textures.
    if (sym == "spirv_buffer_length") {
        auto& v = cached(1, [&](uint32_t) {
            MirInputRef r = result_ref(0);
            MirInputDomain d{0.0, 1073741824.0};
            for (size_t i = 0; i < 2 && i < args.size(); ++i) {
                const BVNode& n = ctx_.nodes()[args[i]];
                const int32_t c = n.op == BVOp::Const ? static_cast<int32_t>(n.imm) : -1;
                (i == 0 ? r.set : r.binding) = c;
            }
            r.length = true;
            if (opts_.describe_input) opts_.describe_input(r, d);
            return new_int(std::move(r), d, std::max<uint32_t>(type_bv_width(rt), 8));
        });
        scalar = v[0];
        return true;
    }
    if (sym == "spirv_buffer_load" || sym == "spirv_tex_fetch" || sym.rfind("spirv_image_", 0) == 0 ||
        sym.rfind("spirv_tex", 0) == 0) {
        // (set, binding, ...): a buffer load's last argument is its byte offset.
        auto const_arg = [&](size_t i) -> int64_t {
            if (i >= args.size()) return -1;
            const BVNode& n = ctx_.nodes()[args[i]];
            return n.op == BVOp::Const ? static_cast<int64_t>(static_cast<int32_t>(n.imm)) : -1;
        };
        const bool is_buffer = sym == "spirv_buffer_load";
        auto described = [&](uint32_t lane, bool is_float, MirInputDomain d, uint32_t w) {
            MirInputRef r = result_ref(lane);
            r.set = static_cast<int32_t>(const_arg(0));
            r.binding = static_cast<int32_t>(const_arg(1));
            if (is_buffer) {
                const int64_t off = const_arg(3);
                r.offset = off >= 0 ? off + 4 * static_cast<int64_t>(lane) : -1;
            }
            if (opts_.describe_input) opts_.describe_input(r, d);
            return is_float ? new_float(std::move(r), d, w) : new_int(std::move(r), d, w);
        };
        // A 32-bit lane of a read-only buffer at a constant offset is its
        // slot's value, whichever load reads it (`u.v.x`, then `u.v`).
        const int64_t cset = const_arg(0), cbinding = const_arg(1), coff = is_buffer ? const_arg(3) : -1;
        const bool by_slot = is_buffer && cset >= 0 && cbinding >= 0 && coff >= 0 && !written_unknown_ &&
                             !written_bindings_.count({cset, cbinding});
        auto slot = [&](uint32_t lane, bool is_float, MirInputDomain d, uint32_t w) {
            if (!by_slot || w != 32) return described(lane, is_float, d, w);
            const auto key = std::make_tuple(cset, cbinding, coff + 4 * static_cast<int64_t>(lane), is_float);
            if (auto it = slot_vars_.find(key); it != slot_vars_.end()) return it->second;
            const BVNodeId v = described(lane, is_float, d, w);
            slot_vars_.emplace(key, v);
            return v;
        };
        if (rt.is_vector()) {
            const Type et = rt.element_type();
            const uint32_t ew = type_bv_width(et);
            lanes = cached(rt.vector_lanes(), [&](uint32_t l) {
                return slot(l, et.is_float(), et.is_float() ? opts_.loaded_float : opts_.default_int, ew);
            });
            return true;
        }
        if (rt.is_void()) return true;
        const uint32_t w = type_bv_width(rt);
        const bool as_float = rt.is_float() || float_bits_.count(call->result()) > 0;
        auto& v = cached(1, [&](uint32_t) {
            return slot(0, as_float, as_float ? opts_.loaded_float : opts_.default_int, w);
        });
        scalar = v[0];
        return true;
    }
    if (sym.rfind("ptx_atom_", 0) == 0 || sym.rfind("spirv_atomic", 0) == 0) {
        if (rt.is_void()) return true;
        scalar = new_int(result_ref(0), {-2147483648.0, 2147483647.0}, type_bv_width(rt));
        unmodelled_.insert(sym + " (memory effect not modelled)");
        return true;
    }
    if (sym.find("sync") != std::string::npos || sym.find("barrier") != std::string::npos) {
        return true;   // ordering only: no value
    }
    // A stage's outputs and stores: values leave the function and nothing it
    // computes depends on them. A demoted fragment keeps running as a helper,
    // so what follows is still checked. A later read of a stored resource
    // takes the loaded domain, not the value stored: that is an assumption.
    if (rt.is_void() && (sym == "spirv_stage_out" || sym == "spirv_set_vertex_position" ||
                         sym == "spirv_set_frag_depth" || sym == "spirv_set_frag_depth_less" ||
                         sym == "spirv_demote_to_helper")) {
        return true;
    }
    if (rt.is_void() && (sym == "spirv_buffer_store" || sym == "spirv_img_store" ||
                         sym.rfind("ptx_shared_store_", 0) == 0)) {
        unmodelled_.insert(sym + " (a later read takes the loaded domain, not the value stored)");
        return true;
    }
    if (call->opcode() == Opcode::call && !rt.is_void()) {
        // Anything else: an unconstrained result, so what depends on it stays unknown.
        unmodelled_.insert(sym);
        if (rt.is_vector()) {
            const Type et = rt.element_type();
            for (uint32_t l = 0; l < rt.vector_lanes(); ++l) {
                MirInputRef r = result_ref(l);
                BVNodeId var = ctx_.make_var(r.label, type_bv_width(et), et.is_float());
                refs_[static_cast<uint32_t>(ctx_.nodes()[var].imm)] = r;
                lanes.push_back(var);
            }
        } else {
            MirInputRef r = result_ref(0);
            r.is_float = rt.is_float();
            BVNodeId var = ctx_.make_var(r.label, type_bv_width(rt), rt.is_float());
            refs_[static_cast<uint32_t>(ctx_.nodes()[var].imm)] = r;
            scalar = var;
        }
        return true;
    }
    return false;
}

void MirValueProver::observe(SymInstEvent& ev) {
    const Instruction* inst = ev.inst;
    auto& vals = *ev.vals;
    auto& vecs = *ev.vec_vals;
    const Opcode op = inst->opcode();
    const Type t = inst->type();
    auto scalar_of = [&](const Value* v) -> BVNodeId {
        auto it = vals.find(v);
        return it == vals.end() ? UINT32_MAX : it->second;
    };
    auto lanes_of = [&](const Value* v) -> const std::vector<BVNodeId>* {
        auto it = vecs.find(v);
        return it == vecs.end() ? nullptr : &it->second;
    };
    auto arith = [&](CheckKind kind, std::vector<const Value*> operands) {
        if (!inst->result()) return;
        BVNodeId r = scalar_of(inst->result());
        if (r == UINT32_MAX) return;
        Occ o;
        o.inst = inst;
        o.kind = kind;
        o.cond = ev.cond;
        o.res = r;
        o.width = type_bv_width(t);
        o.op = std::string(opcode_name(op));
        for (const Value* v : operands) {
            BVNodeId n = scalar_of(v);
            if (n == UINT32_MAX) return;
            o.ops.push_back(n);
        }
        add_occ(std::move(o));
    };
    auto vec_arith = [&](CheckKind kind, size_t nops) {
        if (!inst->result() || !t.is_vector() || !t.element_type().is_float()) return;
        const auto* r = lanes_of(inst->result());
        if (!r) return;
        std::vector<const std::vector<BVNodeId>*> ops;
        for (size_t i = 0; i < nops; ++i) {
            const auto* l = lanes_of(inst->operand(i));
            if (!l || l->size() != r->size()) return;
            ops.push_back(l);
        }
        for (uint32_t lane = 0; lane < r->size(); ++lane) {
            Occ o;
            o.inst = inst;
            o.lane = lane;
            o.kind = kind;
            o.cond = ev.cond;
            o.res = (*r)[lane];
            o.width = type_bv_width(t.element_type());
            o.op = std::string(opcode_name(op));
            for (const auto* l : ops) o.ops.push_back((*l)[lane]);
            add_occ(std::move(o));
        }
    };
    auto out_value = [&](const Value* ptr, int64_t extra, BVNodeId val, uint32_t lane) {
        Out out;
        out.inst = inst;
        out.lane = lane;
        out.cond = ev.cond;
        out.val = val;
        if (ptr) {
            out.param = base_param(ptr, out.offset, out.offset_known);
            out.offset += extra;
        }
        if (out.param == -2) return;   // a local
        outs_.push_back(out);
    };

    switch (op) {
        case Opcode::load:
        case Opcode::load_indexed: {
            if (!inst->result()) break;
            const bool floaty = t.is_float() || float_bits_.count(inst->result()) > 0;
            if (!floaty) break;
            int64_t off = 0;
            bool known = false;
            const int32_t p = base_param(inst->operand(0), off, known);
            if (p == -2) break;
            MirInputRef r;
            r.kind = MirInputRef::Kind::Load;
            r.param = p >= 0 ? static_cast<uint32_t>(p) : 0;
            r.inst = inst;
            r.label = label_of(inst, "load");
            vals[inst->result()] = new_float(std::move(r), load_domain(p), type_bv_width(t));
            break;
        }
        case Opcode::vload: {
            if (!inst->result() || !t.is_vector() || !t.element_type().is_float()) break;
            int64_t off = 0;
            bool known = false;
            const int32_t p = base_param(inst->operand(0), off, known);
            if (p == -2) break;
            std::vector<BVNodeId> lanes;
            for (uint32_t l = 0; l < t.vector_lanes(); ++l) {
                MirInputRef r;
                r.kind = MirInputRef::Kind::Load;
                r.param = p >= 0 ? static_cast<uint32_t>(p) : 0;
                r.inst = inst;
                r.lane = l;
                r.label = label_of(inst, "load") + "[" + std::to_string(l) + "]";
                lanes.push_back(new_float(std::move(r), load_domain(p), type_bv_width(t.element_type())));
            }
            vecs[inst->result()] = std::move(lanes);
            break;
        }
        case Opcode::fconst_f64: {
            // Constant-folded domain errors (e.g. `sqrt(-0.5)` -> `fconst NaN`) must still be
            // checked as reachable NaN/Inf sites so they cannot silently slip past the prover.
            if (inst->result() && !std::isfinite(inst->imm_f64())) {
                arith(CheckKind::Arith, {});
            }
            break;
        }
        case Opcode::add:
        case Opcode::sub:
        case Opcode::mul:
            if (t.is_float()) arith(CheckKind::Arith, {inst->operand(0), inst->operand(1)});
            break;
        case Opcode::sdiv:
            if (t.is_float()) {
                arith(CheckKind::Div, {inst->operand(0), inst->operand(1)});
                break;
            }
            [[fallthrough]];
        case Opcode::udiv:
        case Opcode::smod:
        case Opcode::umod:
            if (t.is_integer() && inst->result()) {
                Occ o;
                o.inst = inst;
                o.kind = CheckKind::IntDiv;
                o.cond = ev.cond;
                o.width = type_bv_width(t);
                o.is_signed = op == Opcode::sdiv || op == Opcode::smod;
                o.op = std::string(opcode_name(op));
                BVNodeId a = scalar_of(inst->operand(0)), b = scalar_of(inst->operand(1));
                if (a == UINT32_MAX || b == UINT32_MAX) break;
                o.ops = {a, b};
                o.res = scalar_of(inst->result());
                add_occ(std::move(o));
            }
            break;
        case Opcode::sqrt_f32:
        case Opcode::sqrt_f64:
        case Opcode::fptrunc_f32_f64:
            arith(CheckKind::Arith, {inst->operand(0)});
            break;
        case Opcode::fma_f32:
        case Opcode::fma_f64: {
            // The executor leaves fma uninterpreted (equivalence checks pair
            // it by name); its value here is the fused operation itself.
            const BVNodeId a = scalar_of(inst->operand(0)), b = scalar_of(inst->operand(1)),
                           c = scalar_of(inst->operand(2));
            if (inst->result() && a != UINT32_MAX && b != UINT32_MAX && c != UINT32_MAX) {
                vals[inst->result()] = ctx_.make_ternary(BVOp::FFma, a, b, c, type_bv_width(t));
            }
            arith(CheckKind::Arith, {inst->operand(0), inst->operand(1), inst->operand(2)});
            break;
        }
        case Opcode::fptosi_i32:
        case Opcode::fptosi_i32_f32:
        case Opcode::fptosi_i64:
        case Opcode::fptosi_i64_f32: {
            if (!inst->result()) break;
            BVNodeId a = scalar_of(inst->operand(0));
            if (a == UINT32_MAX) break;
            Occ o;
            o.inst = inst;
            o.kind = CheckKind::FpToInt;
            o.cond = ev.cond;
            o.ops = {a};
            o.res = scalar_of(inst->result());
            o.width = ctx_.width(a);
            o.int_width = type_bv_width(t);
            o.op = std::string(opcode_name(op));
            add_occ(std::move(o));
            break;
        }
        case Opcode::call:
        case Opcode::patchable_call:
            if (t.is_float() && !math_base_name(inst->symbol()).empty()) {
                std::vector<const Value*> operands(inst->operands().begin(), inst->operands().end());
                arith(CheckKind::Arith, operands);
                if (!occs_.empty() && occs_.back().inst == inst) occs_.back().op = std::string(inst->symbol());
            }
            break;
        case Opcode::vadd:
        case Opcode::vsub:
        case Opcode::vmul:
            vec_arith(CheckKind::Arith, 2);
            break;
        case Opcode::vdiv:
            vec_arith(CheckKind::Div, 2);
            break;
        case Opcode::vfma: {
            const auto* a = lanes_of(inst->operand(0));
            const auto* b = lanes_of(inst->operand(1));
            const auto* c = lanes_of(inst->operand(2));
            if (inst->result() && t.is_vector() && t.element_type().is_float() && a && b && c &&
                a->size() == b->size() && b->size() == c->size()) {
                std::vector<BVNodeId> r;
                for (size_t l = 0; l < a->size(); ++l) {
                    r.push_back(ctx_.make_ternary(BVOp::FFma, (*a)[l], (*b)[l], (*c)[l], type_bv_width(t.element_type())));
                }
                vecs[inst->result()] = std::move(r);
            }
            vec_arith(CheckKind::Arith, 3);
            break;
        }
        case Opcode::vsqrt:
            vec_arith(CheckKind::Arith, 1);
            break;
        case Opcode::store:
        case Opcode::store_indexed: {
            const Value* v = op == Opcode::store ? inst->operand(1) : inst->operand(2);
            if (!v || !(v->type().is_float() || inst->memory_type().is_float())) break;
            if (!v->type().is_float()) break;
            BVNodeId n = scalar_of(v);
            if (n == UINT32_MAX) break;
            out_value(inst->operand(0), inst->offset(), n, 0);
            // An indexed store adds a variable index to the constant offset.
            if (op == Opcode::store_indexed && !outs_.empty() && outs_.back().inst == inst) outs_.back().offset_known = false;
            break;
        }
        case Opcode::vstore: {
            const Value* v = inst->operand(1);
            if (!v || !v->type().is_vector() || !v->type().element_type().is_float()) break;
            const auto* l = lanes_of(v);
            if (!l) break;
            const int64_t eb = static_cast<int64_t>(v->type().element_type().size_in_bytes());
            for (uint32_t lane = 0; lane < l->size(); ++lane) {
                out_value(inst->operand(0), inst->offset() + eb * lane, (*l)[lane], lane);
            }
            break;
        }
        case Opcode::select: {
            if (inst->operand_count() == 3 && !t.is_vector()) {
                const BVNodeId c = scalar_of(inst->operand(0));
                if (c != UINT32_MAX) sel_cond_[inst] = c;
                ++sel_visits_[inst];
            }
            break;
        }
        case Opcode::ret: {
            if (inst->operand_count() == 0 || !inst->operand(0)) break;
            const Value* v = inst->operand(0);
            if (v->type().is_float()) {
                BVNodeId n = scalar_of(v);
                if (n != UINT32_MAX) out_value(nullptr, 0, n, 0);
            } else if (v->type().is_vector() && v->type().element_type().is_float()) {
                if (const auto* l = lanes_of(v)) {
                    for (uint32_t lane = 0; lane < l->size(); ++lane) out_value(nullptr, 0, (*l)[lane], lane);
                }
            }
            break;
        }
        default:
            break;
    }
}

} // namespace brass::verify::mir_vp_detail
