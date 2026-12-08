// Histogram of OpenFHE 1.5.1's error sampler (DiscreteGaussianGeneratorImpl, std 3.19f, the inversion-table path),
// for the sanity check of ofhe_sampler_subgauss.py --freq (not part of the proof).
//   P=/opt/openfhe-1.5.1; I=$P/include/openfhe
//   g++ -O2 -std=c++17 -fopenmp experiments/proofs_check/ofhe_dgg_freq.cpp -I$I -I$I/core -I$I/pke -I$I/binfhe \
//       -I$I/cereal -L$P/lib -lOPENFHEpke -lOPENFHEcore -Wl,-rpath,$P/lib -o /tmp/ofhe_dgg_freq
//   /tmp/ofhe_dgg_freq 200000000 > experiments/proofs_check/out/ofhe_dgg_freq_2e8.txt
#include "openfhe.h"
#include <cstdio>
#include <cstdlib>
#include <map>
using namespace lbcrypto;
int main(int argc, char** argv) {
    long n = argc > 1 ? atol(argv[1]) : 100000000L;
    float sd = 3.19f;  // the default of CCParams (standardDeviation), as in the implementation
    DiscreteGaussianGeneratorImpl<NativeVector> dgg(sd);
    std::map<long, long> h;
    const long chunk = 1L << 20;
    for (long done = 0; done < n; done += chunk)
        for (auto x : dgg.GenerateIntVector(chunk))
            h[x]++;
    for (auto& kv : h)
        printf("%ld %ld\n", kv.first, kv.second);
}
