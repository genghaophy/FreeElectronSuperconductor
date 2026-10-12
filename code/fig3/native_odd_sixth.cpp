// Sixth-order Dirichlet kinetic stencil implemented by odd endpoint reflection.
// Build: g++ -O3 -std=c++17 -fPIC -shared -fopenmp native_odd_sixth.cpp -o native_odd_sixth.so
// Grid j=1,...,N-1; psi(0)=psi(N)=0. Odd periodic reflection makes every
// discrete sine mode an exact eigenvector of this finite-grid operator.
#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <new>
#include <vector>

#if defined(_WIN32)
#define QED_EXPORT __declspec(dllexport)
#else
#define QED_EXPORT
#endif

namespace {
using Complex = std::complex<double>;
static_assert(sizeof(Complex) == 2 * sizeof(double), "complex128 layout required");

inline Complex reflected_value(const Complex* row, std::int64_t j, std::int64_t N) {
    if (j > 0 && j < N) return row[j - 1];
    // Reduction also handles grids shorter than the stencil radius.
    j %= 2 * N;
    if (j < 0) j += 2 * N;
    if (j == 0 || j == N) return Complex(0., 0.);
    if (j < N) return row[j - 1];
    return -row[2 * N - j - 1];
}

inline Complex apply_point(const Complex* row, const double* diagonal,
                           std::size_t i, std::size_t nr, double hop) {
    const std::int64_t j = static_cast<std::int64_t>(i) + 1;
    const std::int64_t N = static_cast<std::int64_t>(nr) + 1;
    return diagonal[i] * row[i]
        + hop * (-1.5 * (reflected_value(row, j - 1, N) + reflected_value(row, j + 1, N))
                 + .15 * (reflected_value(row, j - 2, N) + reflected_value(row, j + 2, N))
                 - (1. / 90.) * (reflected_value(row, j - 3, N) + reflected_value(row, j + 3, N)));
}

int validate(std::size_t batch, std::size_t nr, const double* diagonal,
             double hop, const double* input, double* output) {
    if (!batch || !nr || !diagonal || !input || !output || !std::isfinite(hop)) return -1;
    if (input == output) return -2;
    if (nr > static_cast<std::size_t>(INT64_MAX / 2 - 1) || batch > SIZE_MAX / nr) return -1;
    return 0;
}
}  // namespace

extern "C" QED_EXPORT int qed_odd6_apply(
    std::size_t batch, std::size_t nr, const double* diagonal, double hop,
    const double* input_raw, double* output_raw) {
    const int status = validate(batch, nr, diagonal, hop, input_raw, output_raw);
    if (status) return status;
    try {
        const auto* input = reinterpret_cast<const Complex*>(input_raw);
        auto* output = reinterpret_cast<Complex*>(output_raw);
        #pragma omp parallel for collapse(2) schedule(static)
        for (std::size_t b = 0; b < batch; ++b)
            for (std::size_t i = 0; i < nr; ++i)
                output[b * nr + i] = apply_point(input + b * nr, diagonal + b * nr, i, nr, hop);
        return 0;
    } catch (...) {
        return -4;
    }
}

extern "C" QED_EXPORT int qed_odd6_chebyshev(
    std::size_t batch, std::size_t nr, const double* diagonal, double hop,
    const double* input_raw, const double* coefficients_raw, std::size_t count,
    double* output_raw) {
    const int status = validate(batch, nr, diagonal, hop, input_raw, output_raw);
    if (status) return status;
    if (!coefficients_raw || !count) return -1;
    try {
        const std::size_t size = batch * nr;
        const auto* input = reinterpret_cast<const Complex*>(input_raw);
        const auto* coefficients = reinterpret_cast<const Complex*>(coefficients_raw);
        auto* output = reinterpret_cast<Complex*>(output_raw);
        std::vector<Complex> previous(input, input + size), current(size), following(size);
        // One parallel region serves the complete polynomial. Implicit
        // workshare barriers and the single-region swap preserve recurrence.
        #pragma omp parallel
        {
            #pragma omp for schedule(static)
            for (std::size_t i = 0; i < size; ++i) output[i] = coefficients[0] * previous[i];
            if (count > 1) {
                #pragma omp for collapse(2) schedule(static)
                for (std::size_t b = 0; b < batch; ++b)
                    for (std::size_t i = 0; i < nr; ++i) {
                        const std::size_t pos = b * nr + i;
                        current[pos] = apply_point(previous.data() + b * nr, diagonal + b * nr, i, nr, hop);
                        output[pos] += coefficients[1] * current[pos];
                    }
                for (std::size_t order = 2; order < count; ++order) {
                    #pragma omp for collapse(2) schedule(static)
                    for (std::size_t b = 0; b < batch; ++b)
                        for (std::size_t i = 0; i < nr; ++i) {
                            const std::size_t pos = b * nr + i;
                            following[pos] = 2. * apply_point(current.data() + b * nr, diagonal + b * nr, i, nr, hop) - previous[pos];
                            output[pos] += coefficients[order] * following[pos];
                        }
                    #pragma omp single
                    {
                        previous.swap(current);
                        current.swap(following);
                    }
                }
            }
        }
        return 0;
    } catch (const std::bad_alloc&) {
        return -3;
    } catch (...) {
        return -4;
    }
}
