//! `erf` and `erfc`: the error function, and what it lacks to 1.
//!
//! The approximations are those of `s_erf.c` in fdlibm: "Copyright (C) 1993 by Sun Microsystems,
//! Inc. All rights reserved. Developed at SunPro, a Sun Microsystems, Inc. business. Permission to
//! use, copy, modify, and distribute this software is freely granted, provided that this notice is
//! preserved."

const std = @import("std");

/// `coefficients[0] + coefficients[1] * x + coefficients[2] * x * x + ...`, added up in the order
/// of glibc, so that the last digit is the same.
fn polynomial(x: f64, coefficients: []const f64) f64 {
    const second = x * x;
    const fourth = second * second;
    const powers = [_]f64{ second, fourth, fourth * second, fourth * fourth };
    var result = coefficients[0] + x * coefficients[1];
    for (powers[0 .. (coefficients.len - 1) / 2], 1..) |power, i| {
        const is_pair = 2 * i + 1 < coefficients.len;
        const last = if (is_pair) x * coefficients[2 * i + 1] else 0;
        result += power * (coefficients[2 * i] + last);
    }
    return result;
}

/// The shortest f32 that is close to erf(1).
const near_one = 8.45062911510467529297e-01;

/// What erf(x) / x has beside 1, for an x up to 0.84375.
fn small(x: f64) f64 {
    const above = [_]f64{
        1.28379167095512558561e-01,
        -3.25042107247001499370e-01,
        -2.84817495755985104766e-02,
        -5.77027029648944159157e-03,
        -2.37630166566501626084e-05,
    };
    const below = [_]f64{
        1,
        3.97917223959155352819e-01,
        6.50222499887672944485e-02,
        5.08130628187576562776e-03,
        1.32494738004321644526e-04,
        -3.96022827877536812320e-06,
    };
    return polynomial(x * x, &above) / polynomial(x * x, &below);
}

/// erf(x) without `near_one`, for an x from 0.84375 to 1.25.
fn middle(x: f64) f64 {
    const above = [_]f64{
        -2.36211856075265944077e-03,
        4.14856118683748331666e-01,
        -3.72207876035701323847e-01,
        3.18346619901161753674e-01,
        -1.10894694282396677476e-01,
        3.54783043256182359371e-02,
        -2.16637559486879084300e-03,
    };
    const below = [_]f64{
        1,
        1.06420880400844228286e-01,
        5.40397917702171048937e-01,
        7.18286544141962662868e-02,
        1.26171219808761642112e-01,
        1.36370839120290507362e-02,
        1.19844998467991074170e-02,
    };
    return polynomial(x - 1, &above) / polynomial(x - 1, &below);
}

/// erfc(x) for an x from 1.25 on.
fn large(x: f64) f64 {
    const is_near = x < 1.0 / 0.35;
    const above: []const f64 = if (is_near) &.{
        -9.86494403484714822705e-03,
        -6.93858572707181764372e-01,
        -1.05586262253232909814e+01,
        -6.23753324503260060396e+01,
        -1.62396669462573470355e+02,
        -1.84605092906711035994e+02,
        -8.12874355063065934246e+01,
        -9.81432934416914548592e+00,
    } else &.{
        -9.86494292470009928597e-03,
        -7.99283237680523006574e-01,
        -1.77579549177547519889e+01,
        -1.60636384855821916062e+02,
        -6.37566443368389627722e+02,
        -1.02509513161107724954e+03,
        -4.83519191608651397019e+02,
    };
    const below: []const f64 = if (is_near) &.{
        1,
        1.96512716674392571292e+01,
        1.37657754143519042600e+02,
        4.34565877475229228821e+02,
        6.45387271733267880336e+02,
        4.29008140027567833386e+02,
        1.08635005541779435134e+02,
        6.57024977031928170135e+00,
        -6.04244152148580987438e-02,
    } else &.{
        1,
        3.03380607434824582924e+01,
        3.25792512996573918826e+02,
        1.53672958608443695994e+03,
        3.19985821950859553908e+03,
        2.55305040643316442583e+03,
        4.74528541206955367215e+02,
        -2.24409524465858183362e+01,
    };
    const s = 1 / (x * x);
    // The square of the upper half of x is exact.
    const half: f64 = @bitCast(@as(u64, @bitCast(x)) & 0xffffffff00000000);
    const quotient = polynomial(s, above) / polynomial(s, below);
    return @exp(-half * half - 0.5625) * @exp((half - x) * (half + x) + quotient) / x;
}

pub fn erf(x: f64) f64 {
    const size = @abs(x);
    if (std.math.isNan(x)) return x;
    if (size < 0.84375) return x + x * small(x);
    const result = if (size < 1.25)
        near_one + middle(size)
    else if (size < 6)
        1 - large(size)
    else
        1;
    return std.math.copysign(result, x);
}

pub fn erfc(x: f64) f64 {
    const size = @abs(x);
    if (std.math.isNan(x)) return x;
    if (size < 0.84375) {
        if (x < 0.25) return 1 - (x + x * small(x));
        return 0.5 - (x * small(x) + (x - 0.5));
    }
    if (size < 1.25) {
        return if (x > 0) 1 - near_one - middle(size) else 1 + (near_one + middle(size));
    }
    const rest = if (size < 28) large(size) else 0;
    return if (x > 0) rest else 2 - rest;
}
