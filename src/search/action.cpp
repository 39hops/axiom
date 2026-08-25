#include <ax/search/action.hpp>

#include <ax/sym/budget.hpp>

#include "search_detail.hpp"

#include <algorithm>
#include <chrono>
#include <unordered_map>

namespace ax::search {

const char* to_string(site_kind k) {
  switch (k) {
    case site_kind::whole: return "whole";
    case site_kind::Derivative: return "Derivative";
    case site_kind::Integral: return "Integral";
    case site_kind::Limit: return "Limit";
  }
  return "?";
}

const char* to_string(param_kind k) {
  switch (k) {
    case param_kind::none: return "none";
    case param_kind::u_choice: return "u_choice";
    case param_kind::term_index: return "term_index";
    case param_kind::u_pair: return "u_pair";
  }
  return "?";
}

// --------------------------------------------------- parameter trace

namespace {
thread_local bool g_trace_armed = false;
thread_local std::vector<action_param> g_trace;
}  // namespace

void action_trace_arm() {
  g_trace_armed = true;
  g_trace.clear();
}
bool action_trace_armed() { return g_trace_armed; }
void action_trace_push(param_kind pk, long long a, long long b) {
  if (g_trace_armed) g_trace.push_back({pk, a, b});
}
std::vector<action_param> action_trace_take() {
  g_trace_armed = false;
  return std::move(g_trace);
}

// ------------------------------------------------------------- sites

namespace {

void walk_preorder(const expr& e, const std::string& name,
                   std::vector<expr>& out) {
  if (e.is_fn() && e.name() == name) {
    bool dup = false;
    for (const expr& u : out) dup = dup || u.same(e);
    if (!dup) out.push_back(e);
    // keep walking: nested same-kind carriers (Integral(Integral(...)))
    // are further sites, exactly as legacy collect_atoms
  }
  for (const expr& a : e.args()) walk_preorder(a, name, out);
}

struct expr_key_hash {
  std::size_t operator()(const expr& e) const { return e.hash(); }
};
struct expr_key_eq {
  bool operator()(const expr& a, const expr& b) const { return a.same(b); }
};

}  // namespace

std::vector<expr> preorder_sites(const expr& e, const std::string& name) {
  std::vector<expr> out;
  walk_preorder(e, name, out);
  return out;
}

// ------------------------------------------------------- enumeration

std::vector<action_record> structured_successors(
    const state& s, const rule_set& rules, const successor_options& opt) {
  std::vector<action_record> out;

  const auto want = [&](const std::string& name) {
    if (opt.only_rules != nullptr &&
        std::find(opt.only_rules->begin(), opt.only_rules->end(), name) ==
            opt.only_rules->end())
      return false;
    if (opt.move_filter && !opt.move_filter(name)) return false;
    return true;
  };
  const auto expired = [&] {
    return opt.deadline &&
           std::chrono::steady_clock::now() > *opt.deadline;
  };

  // verify memo: one verify_edge per distinct child expr
  std::unordered_map<expr, bool, expr_key_hash, expr_key_eq> certified;
  const auto certify = [&](const expr& child) {
    if (child.same(s.e)) return false;  // identity is never a move
    auto it = certified.find(child);
    if (it != certified.end()) return it->second;
    const bool ok = verify_edge(s.e, child, rules.external);
    certified.emplace(child, ok);
    return ok;
  };

  // Fire a rule directly (no rule_cache / fire_mask: those are legacy
  // proposal-side optimizations; the structured layer needs the rule to
  // actually run so the parameter trace is populated). Same 8s budget
  // and abort-costs-one-move semantics as the legacy fire().
  const auto run_rule = [&](const rule& r, const expr& node)
      -> std::pair<std::vector<expr>, std::vector<action_param>> {
    action_trace_arm();
    std::vector<expr> rewrites;
    try {
      sym::work_budget_scope budget(std::chrono::milliseconds(8000));
      rewrites = r.second(node);
    } catch (const std::exception&) {
      rewrites.clear();
    }
    auto params = action_trace_take();
    if (params.size() != rewrites.size())
      params.assign(rewrites.size(), action_param{});  // uninstrumented
    return {std::move(rewrites), std::move(params)};
  };

  const auto emit = [&](action_program&& p, const expr& child_expr) {
    if (!certify(child_expr)) return;
    state child{child_expr, s.plies + 1, s.history};
    child.history.push_back(p.rule);
    out.push_back({std::move(p), std::move(child)});
  };

  // Derivative sites (core + macros), first-preorder ordinals
  std::vector<const rule*> drules;
  for (const rule& r : rules.core) drules.push_back(&r);
  if (opt.use_macros)
    for (const rule& r : rules.macros) drules.push_back(&r);
  const auto dsites = preorder_sites(s.e, "Derivative");
  for (std::size_t o = 0; o < dsites.size(); ++o) {
    for (const rule* r : drules) {
      if (expired()) return out;
      if (!want(r->first)) continue;
      auto [rewrites, params] = run_rule(*r, dsites[o]);
      for (std::size_t k = 0; k < rewrites.size(); ++k)
        emit({r->first, site_kind::Derivative, static_cast<int>(o),
              params[k].pk, params[k].a, params[k].b},
             detail::replace_node(s.e, dsites[o], rewrites[k]));
    }
  }

  // Integral sites with the legacy nested multi-limit peel
  std::vector<const rule*> irules;
  for (const rule& r : rules.integral) irules.push_back(&r);
  for (const rule& r : rules.external.int_rules) irules.push_back(&r);
  const auto isites = preorder_sites(s.e, "Integral");
  for (std::size_t o = 0; o < isites.size(); ++o) {
    const expr& node = isites[o];
    const bool nested = node.args().size() > 2;
    const expr inner =
        nested ? expr::integral(node.args()[0], node.args()[1]) : node;
    for (const rule* r : irules) {
      if (expired()) return out;
      if (!want(r->first)) continue;
      auto [rewrites, params] = run_rule(*r, inner);
      for (std::size_t k = 0; k < rewrites.size(); ++k) {
        expr new_node = rewrites[k];
        if (nested) {
          std::vector<expr> a;
          a.push_back(rewrites[k]);
          for (std::size_t i = 2; i < node.args().size(); ++i)
            a.push_back(node.args()[i]);
          new_node = expr::fn("Integral", std::move(a));
        }
        emit({r->first, site_kind::Integral, static_cast<int>(o),
              params[k].pk, params[k].a, params[k].b},
             detail::replace_node(s.e, node, new_node));
      }
    }
  }

  // whole-expression algebra moves (param none, ordinal 0)
  std::vector<const algebra_move*> amoves;
  for (const algebra_move& m : rules.algebra) amoves.push_back(&m);
  for (const algebra_move& m : rules.external.algebra) amoves.push_back(&m);
  for (const algebra_move* m : amoves) {
    if (expired()) return out;
    if (!want(m->first)) continue;
    std::optional<expr> next;
    try {
      next = m->second(s.e);
    } catch (const std::exception&) {
      continue;
    }
    if (next)
      emit({m->first, site_kind::whole, 0, param_kind::none, -1, -1}, *next);
  }

  return out;
}

std::vector<state> apply_program(const state& s, const action_program& p,
                                 const rule_set& rules,
                                 const successor_options& opt) {
  std::vector<state> matches;
  for (auto& rec : structured_successors(s, rules, opt)) {
    if (!(rec.program == p)) continue;
    bool dup = false;
    for (const state& m : matches) dup = dup || m.e.same(rec.child.e);
    if (!dup) matches.push_back(std::move(rec.child));
  }
  return matches;
}

}  // namespace ax::search
