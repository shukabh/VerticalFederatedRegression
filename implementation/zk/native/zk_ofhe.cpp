// zk_ofhe.cpp -- test/benchmark harness on OpenFHE 1.5.1: single-key CKKS key generation exactly as the library does
// it (CryptoContext::KeyGen, EvalAutomorphismKeyGen; hybrid key switching), and conversion of EVALUATION-form key
// polynomials to the COEFFICIENT-form residues the proof takes.  Same context parameters as vfr_native's CKKSCore.
#include "zk_ofhe.h"

#include "openfhe.h"

namespace zk {

using namespace lbcrypto;

struct OfheCtx::Impl {
    CryptoContext<DCRTPoly> cc;
    std::shared_ptr<CryptoParametersCKKSRNS> cp;
    uint32_t N, M, nQ, nP;
};

OfheCtx::OfheCtx(uint32_t logN, uint32_t depth, uint32_t sms, uint32_t fms, uint32_t dnum, bool sec128)
    : impl(std::make_shared<Impl>()) {
    CCParams<CryptoContextCKKSRNS> p;
    p.SetMultiplicativeDepth(depth);
    p.SetScalingModSize(sms);
    p.SetFirstModSize(fms);
    p.SetRingDim(1u << logN);
    p.SetBatchSize(1u << (logN - 1));
    p.SetScalingTechnique(FIXEDMANUAL);
    p.SetKeySwitchTechnique(HYBRID);
    p.SetNumLargeDigits(dnum);
    p.SetSecretKeyDist(UNIFORM_TERNARY);
    p.SetSecurityLevel(sec128 ? HEStd_128_classic : HEStd_NotSet);
    impl->cc = GenCryptoContext(p);
    impl->cc->Enable(PKE);
    impl->cc->Enable(KEYSWITCH);
    impl->cc->Enable(LEVELEDSHE);
    impl->cp = std::dynamic_pointer_cast<CryptoParametersCKKSRNS>(impl->cc->GetCryptoParameters());
    auto pQ  = impl->cp->GetElementParams();
    auto pP  = impl->cp->GetParamsP();
    impl->N  = pQ->GetRingDimension();
    impl->M  = 2 * impl->N;
    impl->nQ = pQ->GetParams().size();
    impl->nP = pP->GetParams().size();
    for (auto& t : pQ->GetParams()) qs.push_back(t->GetModulus().ConvertToInt<uint64_t>());
    for (auto& t : pP->GetParams()) ps.push_back(t->GetModulus().ConvertToInt<uint64_t>());
    N     = impl->N;
    dnum_ = impl->cp->GetNumPartQ();
    alpha = impl->cp->GetNumPerPartQ();
    uint64_t g = 5;
    for (uint32_t i = 0; i + 1 < logN; ++i) {
        evalsum_idx.push_back((uint32_t)g);
        g = (g * g) % impl->M;
    }
}

// tower by tower (NativePoly NTTs, no OpenMP region): safe in a process forked after OpenMP was used
static void to_coeff_rows(const DCRTPoly& p, std::vector<u64>& out, std::vector<u64>& mods) {
    uint32_t k = p.GetNumOfElements(), N = p.GetRingDimension();
    out.resize((size_t)k * N);
    mods.clear();
    for (uint32_t i = 0; i < k; ++i) {
        auto t = p.GetElementAtIndex(i);
        if (t.GetFormat() != Format::COEFFICIENT) t.SetFormat(Format::COEFFICIENT);
        mods.push_back(t.GetModulus().ConvertToInt<uint64_t>());
        for (uint32_t n = 0; n < N; ++n) out[(size_t)i * N + n] = t[n].ConvertToInt<uint64_t>();
    }
}

OfheKeyset OfheCtx::keygen_single(const std::vector<uint32_t>& indices) const {
    auto& I = *impl;
    OfheKeyset ks;
    ks.N  = I.N;
    auto kp = I.cc->KeyGen();
    // s, coefficient form, centred
    {
        DCRTPoly s = kp.secretKey->GetPrivateElement();
        s.SetFormat(Format::COEFFICIENT);
        const auto& t0 = s.GetElementAtIndex(0);
        uint64_t q0    = t0.GetModulus().ConvertToInt<uint64_t>();
        ks.s.resize(I.N);
        for (uint32_t n = 0; n < I.N; ++n) {
            uint64_t v = t0[n].ConvertToInt<uint64_t>();
            int64_t c  = v > q0 / 2 ? (int64_t)v - (int64_t)q0 : (int64_t)v;
            ks.s[n]    = (int8_t)c;
        }
    }
    // public key b = -a s + e (over the towers it has)
    {
        const auto& el = kp.publicKey->GetPublicElements();
        KeyPub k;
        k.name   = "pk";
        k.auto_t = 1;
        std::vector<u64> m2;
        to_coeff_rows(el[0], k.b, k.moduli);
        to_coeff_rows(el[1], k.a, m2);
        k.gadget.assign(k.moduli.size(), 0);
        ks.keys.push_back(std::move(k));
    }
    // rotation (automorphism) keys: b_j = -a_j sigma_{idx^-1}(s) + e_j + [tower in digit j] (P mod q_i) s
    auto km           = I.cc->EvalAutomorphismKeyGen(kp.secretKey, indices);
    const auto& PModq = I.cp->GetPModq();
    for (uint32_t idx : indices) {
        auto ek          = (*km).at(idx);
        const auto& av   = ek->GetAVector();
        const auto& bv   = ek->GetBVector();
        uint32_t inv     = NativeInteger(idx).ModInverse(I.M).ConvertToInt<uint32_t>();
        for (size_t j = 0; j < av.size(); ++j) {
            KeyPub k;
            k.name   = "rk" + std::to_string(idx) + "_d" + std::to_string(j);
            k.auto_t = inv;
            std::vector<u64> m2;
            to_coeff_rows(bv[j], k.b, k.moduli);
            to_coeff_rows(av[j], k.a, m2);
            k.gadget.assign(k.moduli.size(), 0);
            uint32_t start = alpha * j, end = std::min(I.nQ, alpha * (uint32_t)(j + 1));
            for (uint32_t i = start; i < end; ++i) k.gadget[i] = PModq[i].ConvertToInt<uint64_t>();
            ks.keys.push_back(std::move(k));
        }
    }
    I.cc->ClearEvalAutomorphismKeys();
    return ks;
}

std::vector<u64> OfheCtx::to_coeff(const std::vector<u64>& eval_rows, bool QP) const {
    auto& I     = *impl;
    auto params = QP ? I.cp->GetParamsQP() : I.cp->GetElementParams();
    uint32_t k  = params->GetParams().size();
    if (eval_rows.size() != (size_t)k * I.N) throw std::runtime_error("to_coeff: wrong size");
    DCRTPoly p(params, Format::EVALUATION, true);
    for (uint32_t i = 0; i < k; ++i) {
        auto t = p.GetElementAtIndex(i);
        for (uint32_t n = 0; n < I.N; ++n) t[n] = NativeInteger(eval_rows[(size_t)i * I.N + n]);
        p.SetElementAtIndex(i, std::move(t));
    }
    std::vector<u64> out, mods;
    to_coeff_rows(p, out, mods);
    return out;
}

std::vector<u64> OfheCtx::pmodq() const {
    std::vector<u64> r;
    for (auto& x : impl->cp->GetPModq()) r.push_back(x.ConvertToInt<uint64_t>());
    return r;
}

}  // namespace zk
