#include "bv_solver.hpp"

#include <sstream>
#include <string>
#include <string_view>
#include <vector>

namespace brass::verify {

std::string smt2_symbol(std::string_view name) {
    std::string s = "|";
    for (char ch : name) s += (ch == '|' || ch == '\\') ? '_' : ch;
    s += '|';
    return s;
}

std::string smt2_var_symbol(const BVContext& ctx, uint32_t vi) {
    // Two variables may share a name (one per GPU dimension, made twice);
    // a later one is told apart by its index.
    const auto& vars = ctx.vars();
    for (uint32_t j = 0; j < vi; ++j) {
        if (vars[j].name == vars[vi].name) return smt2_symbol(vars[vi].name + "~" + std::to_string(vi));
    }
    return smt2_symbol(vars[vi].name);
}

std::string BVContext::export_smt2(BVNodeId bad_cond, std::string_view comment) const {
    std::ostringstream os;
    os << "; Brass Symbolic Bitvector Equivalence Query\n";
    if (!comment.empty()) os << "; " << comment << "\n";
    // Only the nodes bad_cond reaches: a context is shared by many queries,
    // and every other node is noise to the reader and to the solver.
    std::vector<BVNodeId> cone;
    std::vector<uint32_t> cone_vars;
    compute_cone(bad_cond, cone, cone_vars);
    // Floating-point ops on binary32 / binary64 go out in SMT-LIB's FP theory,
    // over the bit patterns: ((_ to_fp e s) bits) reads one, fp.to_ieee_bv
    // (a Z3 extension) writes one. A NaN result's payload is the solver's
    // choice there, not the operand's as eval_concrete has it, so a float
    // query is checked, not exported exactly. FMin/FMax go out bit for bit as
    // eval_ieee_fmin_fmax has them; FpToSi, whose out-of-range results follow
    // the host, stays a free value.
    auto fp_sort = [](uint32_t w) -> const char* {
        return w == 32 ? "8 24" : (w == 64 ? "11 53" : nullptr);
    };
    auto node_is_fp = [&](const BVNode& n) -> bool {
        const uint32_t aw = (n.a < nodes_.size()) ? nodes_[n.a].width : 0;
        switch (n.op) {
            case BVOp::FAdd: case BVOp::FSub: case BVOp::FMul: case BVOp::FDiv: case BVOp::FFma:
            case BVOp::FSqrt: case BVOp::FFloor: case BVOp::FCeil: case BVOp::FRound:
            case BVOp::FTrunc: case BVOp::FNearbyInt:
                return fp_sort(n.width) != nullptr;
            case BVOp::FEq: case BVOp::FNe: case BVOp::FLt: case BVOp::FLe: case BVOp::FGt: case BVOp::FGe:
                return fp_sort(aw) != nullptr;
            case BVOp::SiToFp:
                return fp_sort(n.width) != nullptr && aw >= 1 && aw <= 64;
            case BVOp::FpExt:
                return aw == 32 && n.width == 64;
            case BVOp::FpTrunc:
                return aw == 64 && n.width == 32;
            case BVOp::FAbs: case BVOp::FNeg:
            case BVOp::FMin: case BVOp::FMax:
                return n.width == 32 || n.width == 64;  // bit-level, as eval_concrete has them
            default:
                return false;
        }
    };
    bool has_arrays_or_uf = false;
    bool has_fp = false;
    for (BVNodeId id : cone) {
        const BVOp op = nodes_[id].op;
        if (op == BVOp::ArrayVar || op == BVOp::Select || op == BVOp::Store || op == BVOp::UF) {
            has_arrays_or_uf = true;
        }
        if (node_is_fp(nodes_[id])) has_fp = true;
    }
    os << (has_fp ? "(set-logic ALL)\n" : has_arrays_or_uf ? "(set-logic QF_AUFBV)\n" : "(set-logic QF_BV)\n");
    for (uint32_t vi : cone_vars) {
        os << "(declare-fun " << smt2_var_symbol(*this, vi) << " () (_ BitVec " << vars_[vi].width << "))\n";
    }
    for (BVNodeId id : cone) {
        if (nodes_[id].op != BVOp::ArrayVar) continue;
        const auto& av = array_vars_[static_cast<size_t>(nodes_[id].imm)];
        os << "(declare-fun " << smt2_symbol(av.name) << " () (Array (_ BitVec " << av.idx_width
           << ") (_ BitVec " << av.elem_width << ")))\n";
    }
    auto is_smt2_supported = [](BVOp op) noexcept {
        switch (op) {
            case BVOp::Const: case BVOp::Var: case BVOp::Extract: case BVOp::Concat:
            case BVOp::ZExt: case BVOp::SExt: case BVOp::Not: case BVOp::Neg:
            case BVOp::And: case BVOp::Or: case BVOp::Xor: case BVOp::Add: case BVOp::Sub:
            case BVOp::Mul: case BVOp::UDiv: case BVOp::SDiv: case BVOp::URem: case BVOp::SRem:
            case BVOp::Shl: case BVOp::LShr: case BVOp::AShr:
            case BVOp::Eq: case BVOp::Ne: case BVOp::Ult: case BVOp::Ule:
            case BVOp::Ugt: case BVOp::Uge: case BVOp::Slt: case BVOp::Sle:
            case BVOp::Sgt: case BVOp::Sge: case BVOp::Ite:
            case BVOp::Clz: case BVOp::Ctz: case BVOp::Popcnt:
            case BVOp::SAddOvf: case BVOp::SSubOvf: case BVOp::SMulOvf:
            case BVOp::UAddOvf: case BVOp::USubOvf: case BVOp::UMulOvf:
            case BVOp::ArrayVar: case BVOp::Select: case BVOp::Store:
                return true;
            default:
                return false;
        }
    };
    for (BVNodeId i : cone) {
        if (!is_smt2_supported(nodes_[i].op) && !node_is_fp(nodes_[i])) {
            os << "(declare-fun uninterp_t" << i << " () (_ BitVec " << nodes_[i].width << "))\n";
        }
    }
    for (BVNodeId i : cone) {
        const BVNode& n = nodes_[i];
        if (n.op == BVOp::ArrayVar || n.op == BVOp::Store) {
            continue;
        }
        os << "(define-fun t" << i << " () (_ BitVec " << n.width << ") ";
        if (node_is_fp(n)) {
            const uint32_t aw = nodes_[n.a].width;
            auto f = [&](BVNodeId id) {
                return std::string("((_ to_fp ") + fp_sort(nodes_[id].width) + ") t" + std::to_string(id) + ")";
            };
            auto bits = [](const std::string& fp) { return "(fp.to_ieee_bv " + fp + ")"; };
            auto cmp = [&](const char* op) {
                return std::string("(ite (") + op + " " + f(n.a) + " " + f(n.b) + ") #b1 #b0)";
            };
            const uint64_t sign = 1ULL << (n.width - 1);
            switch (n.op) {
                case BVOp::FAdd: os << bits("(fp.add RNE " + f(n.a) + " " + f(n.b) + ")"); break;
                case BVOp::FSub: os << bits("(fp.sub RNE " + f(n.a) + " " + f(n.b) + ")"); break;
                case BVOp::FMul: os << bits("(fp.mul RNE " + f(n.a) + " " + f(n.b) + ")"); break;
                case BVOp::FDiv: os << bits("(fp.div RNE " + f(n.a) + " " + f(n.b) + ")"); break;
                case BVOp::FFma: os << bits("(fp.fma RNE " + f(n.a) + " " + f(n.b) + " " + f(n.c) + ")"); break;
                case BVOp::FSqrt: os << bits("(fp.sqrt RNE " + f(n.a) + ")"); break;
                case BVOp::FFloor: os << bits("(fp.roundToIntegral RTN " + f(n.a) + ")"); break;
                case BVOp::FCeil: os << bits("(fp.roundToIntegral RTP " + f(n.a) + ")"); break;
                case BVOp::FTrunc: os << bits("(fp.roundToIntegral RTZ " + f(n.a) + ")"); break;
                case BVOp::FRound: os << bits("(fp.roundToIntegral RNA " + f(n.a) + ")"); break;
                case BVOp::FNearbyInt: os << bits("(fp.roundToIntegral RNE " + f(n.a) + ")"); break;
                case BVOp::FEq: os << cmp("fp.eq"); break;
                case BVOp::FNe: os << "(ite (fp.eq " << f(n.a) << " " << f(n.b) << ") #b0 #b1)"; break;
                case BVOp::FLt: os << cmp("fp.lt"); break;
                case BVOp::FLe: os << cmp("fp.leq"); break;
                case BVOp::FGt: os << cmp("fp.gt"); break;
                case BVOp::FGe: os << cmp("fp.geq"); break;
                case BVOp::SiToFp:
                    os << bits(std::string("((_ to_fp ") + fp_sort(n.width) + ") RNE t" + std::to_string(n.a) + ")");
                    break;
                case BVOp::FpExt: os << bits("((_ to_fp 11 53) RNE " + f(n.a) + ")"); break;
                case BVOp::FpTrunc: os << bits("((_ to_fp 8 24) RNE " + f(n.a) + ")"); break;
                case BVOp::FAbs: os << "(bvand t" << n.a << " (_ bv" << (width_mask(n.width) & ~sign) << " " << n.width << "))"; break;
                case BVOp::FNeg: os << "(bvxor t" << n.a << " (_ bv" << sign << " " << n.width << "))"; break;
                case BVOp::FMin:
                case BVOp::FMax: {
                    // eval_ieee_fmin_fmax: both NaN -> a quieted; one NaN -> the other;
                    // two zeros -> by sign; else the smaller (larger), b on a tie.
                    const bool mx = n.op == BVOp::FMax;
                    const std::string ta = "t" + std::to_string(n.a), tb = "t" + std::to_string(n.b);
                    const std::string wz = std::to_string(n.width);
                    const uint64_t quiet = 1ULL << (n.width == 32 ? 22 : 51);
                    auto is_nan = [&](BVNodeId id) { return "(fp.isNaN " + f(id) + ")"; };
                    auto is_zero = [&](const std::string& t) {
                        return "(= (bvand " + t + " (_ bv" + std::to_string(width_mask(n.width) & ~sign) + " " + wz +
                               ")) (_ bv0 " + wz + "))";
                    };
                    os << "(ite (and " << is_nan(n.a) << " " << is_nan(n.b) << ") (bvor " << ta << " (_ bv" << quiet
                       << " " << wz << ")) (ite " << is_nan(n.a) << " " << tb << " (ite " << is_nan(n.b) << " " << ta
                       << " (ite (and " << is_zero(ta) << " " << is_zero(tb) << ") (" << (mx ? "bvand " : "bvor ")
                       << ta << " " << tb << ") (ite (" << (mx ? "fp.gt " : "fp.lt ") << f(n.a) << " " << f(n.b)
                       << ") " << ta << " " << tb << ")))))";
                    break;
                }
                default: break;
            }
            (void)aw;
            os << ")\n";
            continue;
        }
        auto r = [&](BVNodeId id) {
            if (id < nodes_.size() && (nodes_[id].op == BVOp::ArrayVar || nodes_[id].op == BVOp::Store)) {
                auto fmt = [&](auto& self, BVNodeId sid) -> std::string {
                    if (sid >= nodes_.size()) return "t" + std::to_string(sid);
                    const auto& sn = nodes_[sid];
                    if (sn.op == BVOp::ArrayVar) return smt2_symbol(array_vars_[static_cast<size_t>(sn.imm)].name);
                    if (sn.op == BVOp::Store) {
                        return "(store " + self(self, sn.a) + " t" + std::to_string(sn.b) +
                               " t" + std::to_string(sn.c) + ")";
                    }
                    return "t" + std::to_string(sid);
                };
                return fmt(fmt, id);
            }
            return "t" + std::to_string(id);
        };
        switch (n.op) {
            case BVOp::Const:   os << "(_ bv" << (n.imm & width_mask(n.width)) << " " << n.width << ")"; break;
            case BVOp::Var:     os << smt2_var_symbol(*this, static_cast<uint32_t>(n.imm)); break;
            case BVOp::Extract: os << "((_ extract " << n.imm << " " << n.extra << ") " << r(n.a) << ")"; break;
            case BVOp::Concat:  os << "(concat " << r(n.a) << " " << r(n.b) << ")"; break;
            case BVOp::ZExt:    os << "((_ zero_extend " << n.extra << ") " << r(n.a) << ")"; break;
            case BVOp::SExt:    os << "((_ sign_extend " << n.extra << ") " << r(n.a) << ")"; break;
            case BVOp::Not: os << "(bvnot " << r(n.a) << ")"; break;
            case BVOp::Neg: os << "(bvneg " << r(n.a) << ")"; break;
            case BVOp::And: os << "(bvand " << r(n.a) << " " << r(n.b) << ")"; break;
            case BVOp::Or:  os << "(bvor "  << r(n.a) << " " << r(n.b) << ")"; break;
            case BVOp::Xor: os << "(bvxor " << r(n.a) << " " << r(n.b) << ")"; break;
            case BVOp::Add: os << "(bvadd " << r(n.a) << " " << r(n.b) << ")"; break;
            case BVOp::Sub: os << "(bvsub " << r(n.a) << " " << r(n.b) << ")"; break;
            case BVOp::Mul: os << "(bvmul " << r(n.a) << " " << r(n.b) << ")"; break;
            case BVOp::UDiv:
            case BVOp::SDiv:
            case BVOp::URem:
            case BVOp::SRem: {
                const char* op_s = (n.op == BVOp::UDiv) ? "bvudiv"
                                 : (n.op == BVOp::SDiv) ? "bvsdiv"
                                 : (n.op == BVOp::URem) ? "bvurem" : "bvsrem";
                os << "(ite (= " << r(n.b) << " (_ bv0 " << n.width << ")) (_ bv0 " << n.width << ") ("
                   << op_s << " " << r(n.a) << " " << r(n.b) << "))";
                break;
            }
            case BVOp::Shl:
            case BVOp::LShr:
            case BVOp::AShr: {
                const char* op_s = (n.op == BVOp::Shl) ? "bvshl" : (n.op == BVOp::LShr ? "bvlshr" : "bvashr");
                os << "(" << op_s << " " << r(n.a) << " (bvand " << r(n.b)
                   << " (_ bv" << shift_mask(n.width) << " " << n.width << ")))";
                break;
            }
            case BVOp::Eq:  os << "(ite (= "     << r(n.a) << " " << r(n.b) << ") #b1 #b0)"; break;
            case BVOp::Ne:  os << "(ite (distinct " << r(n.a) << " " << r(n.b) << ") #b1 #b0)"; break;
            case BVOp::Ult: os << "(ite (bvult " << r(n.a) << " " << r(n.b) << ") #b1 #b0)"; break;
            case BVOp::Ule: os << "(ite (bvule " << r(n.a) << " " << r(n.b) << ") #b1 #b0)"; break;
            case BVOp::Ugt: os << "(ite (bvugt " << r(n.a) << " " << r(n.b) << ") #b1 #b0)"; break;
            case BVOp::Uge: os << "(ite (bvuge " << r(n.a) << " " << r(n.b) << ") #b1 #b0)"; break;
            case BVOp::Slt: os << "(ite (bvslt " << r(n.a) << " " << r(n.b) << ") #b1 #b0)"; break;
            case BVOp::Sle: os << "(ite (bvsle " << r(n.a) << " " << r(n.b) << ") #b1 #b0)"; break;
            case BVOp::Sgt: os << "(ite (bvsgt " << r(n.a) << " " << r(n.b) << ") #b1 #b0)"; break;
            case BVOp::Sge: os << "(ite (bvsge " << r(n.a) << " " << r(n.b) << ") #b1 #b0)"; break;
            case BVOp::Ite: {
                const uint32_t cw = (n.a < nodes_.size()) ? nodes_[n.a].width : 1u;
                if (cw == 1) os << "(ite (= " << r(n.a) << " #b1) " << r(n.b) << " " << r(n.c) << ")";
                else os << "(ite (distinct " << r(n.a) << " (_ bv0 " << cw << ")) " << r(n.b) << " " << r(n.c) << ")";
                break;
            }
            case BVOp::UAddOvf: {
                const uint32_t aw = (n.a < nodes_.size()) ? nodes_[n.a].width : n.width;
                os << "((_ extract " << aw << " " << aw << ") (bvadd ((_ zero_extend 1) " << r(n.a)
                   << ") ((_ zero_extend 1) " << r(n.b) << ")))";
                break;
            }
            case BVOp::USubOvf:
                os << "(ite (bvult " << r(n.a) << " " << r(n.b) << ") #b1 #b0)";
                break;
            case BVOp::UMulOvf: {
                const uint32_t aw = (n.a < nodes_.size()) ? nodes_[n.a].width : n.width;
                os << "(ite (= ((_ extract " << (2 * aw - 1) << " " << aw << ") (bvmul ((_ zero_extend " << aw
                   << ") " << r(n.a) << ") ((_ zero_extend " << aw << ") " << r(n.b) << "))) (_ bv0 " << aw
                   << ")) #b0 #b1)";
                break;
            }
            case BVOp::SAddOvf: {
                const uint32_t aw = (n.a < nodes_.size()) ? nodes_[n.a].width : n.width;
                const uint32_t msb = aw ? (aw - 1) : 0;
                os << "(let ((sa ((_ extract " << msb << " " << msb << ") " << r(n.a)
                   << ")) (sb ((_ extract " << msb << " " << msb << ") " << r(n.b)
                   << ")) (sr ((_ extract " << msb << " " << msb << ") (bvadd " << r(n.a) << " " << r(n.b)
                   << ")))) (bvand (bvxnor sa sb) (bvxor sa sr)))";
                break;
            }
            case BVOp::SSubOvf: {
                const uint32_t aw = (n.a < nodes_.size()) ? nodes_[n.a].width : n.width;
                const uint32_t msb = aw ? (aw - 1) : 0;
                os << "(let ((sa ((_ extract " << msb << " " << msb << ") " << r(n.a)
                   << ")) (sb ((_ extract " << msb << " " << msb << ") " << r(n.b)
                   << ")) (sr ((_ extract " << msb << " " << msb << ") (bvsub " << r(n.a) << " " << r(n.b)
                   << ")))) (bvand (bvxor sa sb) (bvxor sa sr)))";
                break;
            }
            case BVOp::SMulOvf: {
                const uint32_t aw = (n.a < nodes_.size()) ? nodes_[n.a].width : n.width;
                os << "(let ((p (bvmul ((_ sign_extend " << aw << ") " << r(n.a)
                   << ") ((_ sign_extend " << aw << ") " << r(n.b) << ")))) (ite (distinct p ((_ sign_extend " << aw
                   << ") ((_ extract " << (aw ? aw - 1 : 0) << " 0) p))) #b1 #b0))";
                break;
            }
            case BVOp::Clz: {
                for (uint32_t k = 0; k < n.width; ++k) {
                    const uint32_t bit = n.width - 1 - k;
                    os << "(ite (= ((_ extract " << bit << " " << bit << ") " << r(n.a) << ") #b1) (_ bv"
                       << k << " " << n.width << ") ";
                }
                os << "(_ bv" << n.width << " " << n.width << ")";
                for (uint32_t k = 0; k < n.width; ++k) os << ")";
                break;
            }
            case BVOp::Ctz: {
                for (uint32_t k = 0; k < n.width; ++k) {
                    os << "(ite (= ((_ extract " << k << " " << k << ") " << r(n.a) << ") #b1) (_ bv"
                       << k << " " << n.width << ") ";
                }
                os << "(_ bv" << n.width << " " << n.width << ")";
                for (uint32_t k = 0; k < n.width; ++k) os << ")";
                break;
            }
            case BVOp::Popcnt: {
                if (n.width == 1) {
                    os << r(n.a);
                } else {
                    for (uint32_t k = 0; k + 1 < n.width; ++k) os << "(bvadd ";
                    for (uint32_t k = 0; k < n.width; ++k) {
                        if (k > 0) os << " ";
                        os << "((_ zero_extend " << (n.width - 1) << ") ((_ extract " << k << " " << k << ") "
                           << r(n.a) << "))";
                        if (k > 0) os << ")";
                    }
                }
                break;
            }
            case BVOp::Select: os << "(select " << r(n.a) << " " << r(n.b) << ")"; break;
            case BVOp::UF:     os << "uninterp_t" << i; break;
            default:           os << "uninterp_t" << i; break;
        }
        os << ")\n";
    }
    // Emit the matching hardware IEEE-754 non-tag-payload NaN preservation axiom
    // used by BitBlaster (bv_cdcl.cpp) for 64-bit FP arithmetic/rounding nodes so
    // the SMT-LIB2 VC and the CNF/LRAT VC are strictly equisatisfiable.
    for (BVNodeId i : cone) {
        const BVNode& n = nodes_[i];
        const bool is_unary = (n.op == BVOp::FSqrt || n.op == BVOp::FFloor || n.op == BVOp::FCeil ||
                               n.op == BVOp::FRound || n.op == BVOp::FTrunc || n.op == BVOp::FNearbyInt);
        const bool is_binary = (n.op == BVOp::FAdd || n.op == BVOp::FSub || n.op == BVOp::FMul ||
                                n.op == BVOp::FDiv);
        if (n.width == 64 && (is_unary || is_binary) &&
            n.a < nodes_.size() && nodes_[n.a].width == 64 &&
            (!is_binary || (n.b < nodes_.size() && nodes_[n.b].width == 64))) {
            auto bad_nan = [](BVNodeId id) {
                const std::string s = "t" + std::to_string(id);
                return "(and (= ((_ extract 62 52) " + s + ") #b11111111111) "
                       "(not (= ((_ extract 50 48) " + s + ") #b000)))";
            };
            os << "(assert (or " << bad_nan(n.a);
            if (is_binary) os << " " << bad_nan(n.b);
            os << " (not " << bad_nan(i) << ")))\n";
        }
    }
    const uint32_t bad_w = (bad_cond < nodes_.size()) ? nodes_[bad_cond].width : 1u;
    if (bad_w == 1) {
        os << "(assert (= t" << bad_cond << " #b1))\n";
    } else {
        os << "(assert (distinct t" << bad_cond << " (_ bv0 " << bad_w << ")))\n";
    }
    os << "(check-sat)\n";
    return os.str();
}

} // namespace brass::verify
