#pragma once
/** @file action.hpp Structured ActionProgram surface (Tranche A,
    relay 2026-08-24-0 + amendment; docs/specs/2026-08-25-mathcyber-
    action-abi.md).

    Additive model/search ABI ALONGSIDE successors(): every accepted
    child is addressed by (rule, site, semantic parameter) instead of a
    bare rule name. Site ordinals follow the FIRST-PREORDER UNIQUE law
    over Axiom's own tree (deliberately NOT the legacy sorted_atoms
    count_ops order, which is untouched). Semantic parameters come from
    the rules' own emission loops via a thread-local trace armed only
    here — never from child keys, hashes, or sort order. Legacy
    successors() behavior is byte-identical when this surface is
    unused. */
#include <ax/search/search.hpp>

namespace ax::search {

enum class site_kind { whole, Derivative, Integral, Limit };
enum class param_kind { none, u_choice, term_index, u_pair };
// u_pair is an AXIOM EXTENSION (legacy i_parts pair-u branch, args>=3):
// fenced, never valid in house interchange.

const char* to_string(site_kind k);
const char* to_string(param_kind k);

struct action_program {
  std::string rule;
  site_kind kind = site_kind::whole;
  int site_ordinal = 0;
  param_kind pk = param_kind::none;
  long long param_index = -1;
  long long param_index2 = -1;  // u_pair only

  bool operator==(const action_program& o) const {
    return rule == o.rule && kind == o.kind &&
           site_ordinal == o.site_ordinal && pk == o.pk &&
           param_index == o.param_index && param_index2 == o.param_index2;
  }
};

struct action_record {
  action_program program;
  state child;
};

/** Structurally unique operator sites of the named carrier, ranked by
    first preorder occurrence (node before args, args in stored
    canonical order). Hash-consed same() duplicates are ONE value-level
    site. Index in the returned vector == site_ordinal. */
std::vector<expr> preorder_sites(const expr& e, const std::string& name);

/** Structured successor enumeration. Child set (distinct exprs) agrees
    with legacy successors() over the shared options; each record
    additionally carries its ActionProgram. Deterministic rules and
    algebra moves carry param_kind::none — a (rule, site) resolving to
    more than one distinct accepted child is a same-program/different-
    child collision the caller can observe (records are never silently
    deduplicated across programs). verify_edge certifies every child. */
std::vector<action_record> structured_successors(
    const state& s, const rule_set& rules, const successor_options& opt = {});

/** Replay: the distinct accepted children the program resolves to.
    size 0 = unaddressable, 1 = the decoded child, >1 = collision. */
std::vector<state> apply_program(const state& s, const action_program& p,
                                 const rule_set& rules,
                                 const successor_options& opt = {});

// --------------------------------------------------- parameter trace
/** Thread-local semantic-parameter trace (deriv_trace pattern). Armed
    only by structured_successors around a rule fire; instrumented rules
    (i_parts, i_unprod) push exactly one record per emitted rewrite.
    Unarmed pushes are no-ops, so legacy paths are unaffected. */
struct action_param {
  param_kind pk = param_kind::none;
  long long a = -1;
  long long b = -1;
};
void action_trace_arm();
bool action_trace_armed();
void action_trace_push(param_kind pk, long long a, long long b = -1);
std::vector<action_param> action_trace_take();  // disarms

}  // namespace ax::search
