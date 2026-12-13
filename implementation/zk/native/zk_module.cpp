// zk_module.cpp -- pybind11 bindings of the key well-formedness proof (module zk_native).
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "zk_core.h"
#include "zk_internal.h"
#include "zk_ofhe.h"

namespace py = pybind11;
using namespace zk;

using U64A = py::array_t<uint64_t, py::array::c_style | py::array::forcecast>;
using I64A = py::array_t<int64_t, py::array::c_style | py::array::forcecast>;
using I8A  = py::array_t<int8_t, py::array::c_style | py::array::forcecast>;

static std::vector<u64> vec_u64(const U64A& a) { return std::vector<u64>(a.data(), a.data() + a.size()); }

static KeyPub key_from_dict(const py::dict& d, uint32_t N) {
    KeyPub k;
    k.name   = d.contains("name") ? d["name"].cast<std::string>() : std::string("key");
    k.moduli = d["moduli"].cast<std::vector<u64>>();
    k.gadget = d["gadget"].cast<std::vector<u64>>();
    k.auto_t = d["auto_t"].cast<uint32_t>();
    U64A a = d["a"].cast<U64A>(), b = d["b"].cast<U64A>();
    if ((size_t)a.size() != k.moduli.size() * N || (size_t)b.size() != k.moduli.size() * N)
        throw std::runtime_error("key " + k.name + ": a, b must be (towers, N)");
    k.a = vec_u64(a), k.b = vec_u64(b);
    return k;
}

static py::dict key_to_dict(const KeyPub& k, uint32_t N) {
    py::dict d;
    size_t T = k.moduli.size();
    d["name"]   = k.name;
    d["moduli"] = k.moduli;
    d["gadget"] = k.gadget;
    d["auto_t"] = k.auto_t;
    U64A a({T, (size_t)N}), b({T, (size_t)N});
    memcpy(a.mutable_data(), k.a.data(), k.a.size() * 8);
    memcpy(b.mutable_data(), k.b.data(), k.b.size() * 8);
    d["a"] = a, d["b"] = b;
    return d;
}

static py::dict stats_dict(const ProofStats& p) {
    py::dict d;
    d["accepted"]    = p.accepted;
    d["reason"]      = p.reason;
    d["t_setup"]     = p.t_setup;
    d["t_commit"]    = p.t_commit;
    d["t_linear"]    = p.t_linear;
    d["t_derive"]    = p.t_derive;
    d["t_poly"]      = p.t_poly;
    d["t_total"]     = p.t_total;
    d["bytes_sent"]  = p.bytes_sent;
    d["bytes_recv"]  = p.bytes_recv;
    d["n_committed"] = p.n_committed;
    d["D"]           = p.D;
    return d;
}

static std::vector<i64> errors_vec(const I64A& e, const Statement& st) {
    if ((size_t)e.size() != st.keys.size() * (size_t)st.N) throw std::runtime_error("errors must be (K, N)");
    return std::vector<i64>(e.data(), e.data() + e.size());
}
static std::vector<int8_t> s_vec(const I8A& s, const Statement& st) {
    if ((size_t)s.size() != st.N) throw std::runtime_error("s must have N entries");
    return std::vector<int8_t>(s.data(), s.data() + s.size());
}

PYBIND11_MODULE(zk_native, m) {
    m.doc() = "VOLE-based zero-knowledge proof of CKKS key well-formedness (emp-ot sVOLE, QuickSilver-style checks)";

    py::class_<Statement>(m, "Statement")
        .def(py::init([](uint32_t N, py::list keys, int64_t Be, std::vector<std::pair<int, int64_t>> digits,
                         int64_t B2e, int64_t Hs, int W, int threads) {
                 Statement st;
                 st.N = N, st.Be = Be, st.B2e = B2e, st.Hs = Hs, st.W = W, st.threads = threads;
                 for (auto& d : digits) st.digits.push_back(Digit{d.first, d.second});
                 for (auto h : keys) st.keys.push_back(key_from_dict(h.cast<py::dict>(), N));
                 make_layout(st);   // validate now
                 return st;
             }),
             py::arg("N"), py::arg("keys"), py::arg("Be"), py::arg("digits"), py::arg("B2e") = 0, py::arg("Hs") = 0,
             py::arg("W") = 30, py::arg("threads") = 0)
        .def_readonly("N", &Statement::N)
        .def_readonly("Be", &Statement::Be)
        .def_readonly("B2e", &Statement::B2e)
        .def_readonly("Hs", &Statement::Hs)
        .def_property_readonly("K", [](const Statement& s) { return s.keys.size(); })
        .def("digest", [](const Statement& s) { return py::bytes(statement_digest(s)); })
        .def("layout", [](const Statement& s) {
            Layout L = make_layout(s);
            py::dict d;
            d["n_committed"] = L.n_total;
            d["n_phase1"]    = L.n_phase1;
            d["D"]           = L.D;
            d["nby_e"]       = L.nby_e;
            d["nby_s"]       = L.nby_s;
            py::list pr;
            for (auto& p : L.primes) {
                py::dict q;
                q["q"]       = p.q;
                q["uses"]    = p.uses.size();
                q["nbk"]     = p.nbk;
                q["nbc"]     = p.nbc;
                q["L1"]      = p.L1;
                q["log2_Z1"] = p.log2_Z1;
                q["log2_Z2"] = p.log2_Z2;
                pr.append(q);
            }
            d["primes"] = pr;
            return d;
        })
        .def("key", [](const Statement& s, size_t i) { return key_to_dict(s.keys.at(i), s.N); });

    m.def("prove", [](int fd, const Statement& st, I8A s, I64A e, bool strict) {
              auto sv = s_vec(s, st);
              auto ev = errors_vec(e, st);
              ProofStats p;
              {
                  py::gil_scoped_release rel;
                  p = run_prover(fd, st, sv, ev, strict);
              }
              return stats_dict(p);
          },
          py::arg("fd"), py::arg("statement"), py::arg("s"), py::arg("errors"), py::arg("strict") = true);
    m.def("verify", [](int fd, const Statement& st) {
              ProofStats p;
              {
                  py::gil_scoped_release rel;
                  p = run_verifier(fd, st);
              }
              return stats_dict(p);
          },
          py::arg("fd"), py::arg("statement"));
    m.def("plain_check", [](const Statement& st, I8A s, I64A e) {
        PlainReport R;
        auto sv = s_vec(s, st);
        auto ev = errors_vec(e, st);
        {
            py::gil_scoped_release rel;
            R = plain_check(st, sv, ev);
        }
        py::dict d;
        d["key_ok"]    = R.key_ok;
        d["s_ternary"] = R.s_ternary;
        d["e_linf_ok"] = R.e_linf_ok;
        d["e_l2_ok"]   = R.e_l2_ok;
        d["s_l2_ok"]   = R.s_l2_ok;
        d["max_abs_e"] = R.max_abs_e;
        d["max_l2e"]   = R.max_l2e;
        d["l2s"]       = R.l2s;
        return d;
    });
    m.def("recover_errors", [](const Statement& st, I8A s) {
        auto sv = s_vec(s, st);
        std::vector<bool> cons;
        std::vector<i64> e;
        {
            py::gil_scoped_release rel;
            e = recover_errors(st, sv, cons);
        }
        I64A out({st.keys.size(), (size_t)st.N});
        memcpy(out.mutable_data(), e.data(), e.size() * 8);
        return py::make_tuple(out, cons);
    });
    m.def("negacyclic_mul", [](U64A x, U64A y, uint64_t q) { return negacyclic_mul(vec_u64(x), vec_u64(y), q); });
    m.def("negacyclic_mul_naive",
          [](U64A x, U64A y, uint64_t q) { return negacyclic_mul_naive(vec_u64(x), vec_u64(y), q); });
    m.def("auto_map", [](uint32_t N, uint32_t t) {
        AutoMap a = auto_map(N, t);
        return py::make_tuple(a.pos, a.neg);
    });

    py::class_<OfheCtx>(m, "OfheCtx")
        .def(py::init<uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, bool>(), py::arg("logN"), py::arg("depth"),
             py::arg("scaling_mod_size"), py::arg("first_mod_size"), py::arg("dnum"), py::arg("sec128"))
        .def_readonly("qs", &OfheCtx::qs)
        .def_readonly("ps", &OfheCtx::ps)
        .def_readonly("N", &OfheCtx::N)
        .def_readonly("dnum", &OfheCtx::dnum_)
        .def_readonly("alpha", &OfheCtx::alpha)
        .def_readonly("evalsum_indices", &OfheCtx::evalsum_idx)
        .def("pmodq", &OfheCtx::pmodq)
        .def("keygen_single", [](const OfheCtx& c, std::vector<uint32_t> idx) {
            OfheKeyset ks;
            {
                py::gil_scoped_release rel;
                ks = c.keygen_single(idx);
            }
            py::dict d;
            I8A s((size_t)ks.N);
            memcpy(s.mutable_data(), ks.s.data(), ks.N);
            d["s"] = s;
            py::list keys;
            for (auto& k : ks.keys) keys.append(key_to_dict(k, ks.N));
            d["keys"] = keys;
            return d;
        })
        .def("to_coeff", [](const OfheCtx& c, U64A rows, bool QP) {
            auto out = c.to_coeff(vec_u64(rows), QP);
            size_t T = out.size() / c.N;
            U64A a({T, (size_t)c.N});
            memcpy(a.mutable_data(), out.data(), out.size() * 8);
            return a;
        });
}
