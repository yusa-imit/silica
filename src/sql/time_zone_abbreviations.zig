//! The abbreviations of time zones that a time can have, such as KST and EST, as in the default
//! list of PostgreSQL. Several places can have the same one, and only one of them counts: IST is
//! the time of Israel.

const std = @import("std");

const time_zone = @import("time_zone.zig");
const Clock = time_zone.Clock;
const Zone = time_zone.Zone;

const Meaning = union(enum) {
    clock: struct { minutes: i32, is_summer: bool },
    /// The name of a zone where the abbreviation has not always had the same offset.
    place: []const u8,
};

/// Whether a time is one in UTC, or what clocks show at the place.
pub const Sight = enum { utc, local };

/// The clock that an abbreviation stands for at a time in seconds since 1970. Null if it stands for
/// none.
pub fn clockOf(abbreviation: []const u8, time_s: i64, sight: Sight) ?Clock {
    return switch (meanings.get(abbreviation) orelse return null) {
        .clock => |clock| .{
            .offset_s = clock.minutes * 60,
            .abbreviation = .of(abbreviation),
            .is_summer = clock.is_summer,
        },
        .place => |name| clock: {
            // SAFETY: a test looks for all of these places.
            const zone = Zone.find(name) orelse unreachable;
            const clock = switch (sight) {
                .utc => zone.clockAt(time_s),
                .local => zone.clockOfLocal(time_s),
            };
            const instant_s = if (sight == .utc) time_s else time_s - clock.offset_s;
            break :clock zone.clockNamed(abbreviation, instant_s) orelse clock;
        },
    };
}

/// All abbreviations.
pub fn names() []const []const u8 {
    return meanings.keys();
}

const meanings = map: {
    var pairs: [standard.len + summer.len + places.len]struct { []const u8, Meaning } = undefined;
    for (standard, pairs[0..standard.len]) |entry, *pair| {
        pair.* = .{ entry[0], .{ .clock = .{ .minutes = entry[1], .is_summer = false } } };
    }
    for (summer, pairs[standard.len..][0..summer.len]) |entry, *pair| {
        pair.* = .{ entry[0], .{ .clock = .{ .minutes = entry[1], .is_summer = true } } };
    }
    for (places, pairs[standard.len + summer.len ..]) |entry, *pair| {
        pair.* = .{ entry[0], .{ .place = entry[1] } };
    }
    @setEvalBranchQuota(100_000);
    break :map std.StaticStringMapWithEql(Meaning, std.ascii.eqlIgnoreCase).initComptime(pairs);
};

const Entry = struct { []const u8, i32 };

/// Minutes ahead of UTC.
const standard = [_]Entry{
    .{ "ACST", 570 },  .{ "ACT", -300 },  .{ "ACWST", 525 }, .{ "AEST", 600 },  .{ "AFT", 270 },
    .{ "AKST", -540 }, .{ "ALMT", 360 },  .{ "AMT", -240 },  .{ "AST", -240 },  .{ "AWST", 480 },
    .{ "AZOT", -60 },  .{ "BDT", 360 },   .{ "BNT", 480 },   .{ "BORT", 480 },  .{ "BOT", -240 },
    .{ "BRA", -180 },  .{ "BRT", -180 },  .{ "BTT", 360 },   .{ "CAST", 570 },  .{ "CCT", 480 },
    .{ "CET", 60 },    .{ "CHAST", 765 }, .{ "CHUT", 600 },  .{ "COT", -300 },  .{ "CST", -360 },
    .{ "CXT", 420 },   .{ "DDUT", 600 },  .{ "EAT", 180 },   .{ "EET", 120 },   .{ "EGT", -60 },
    .{ "EST", -300 },  .{ "FET", 180 },   .{ "FJT", 720 },   .{ "FNT", -120 },  .{ "GALT", -360 },
    .{ "GAMT", -540 }, .{ "GFT", -180 },  .{ "GILT", 720 },  .{ "GMT", 0 },     .{ "HKT", 480 },
    .{ "HST", -600 },  .{ "ICT", 420 },   .{ "IRT", 210 },   .{ "IST", 120 },   .{ "JAYT", 540 },
    .{ "JST", 540 },   .{ "KST", 540 },   .{ "LHST", 630 },  .{ "LIGT", 600 },  .{ "MART", -570 },
    .{ "MET", 60 },    .{ "MEZ", 60 },    .{ "MHT", 720 },   .{ "MMT", 390 },   .{ "MPT", 600 },
    .{ "MST", -420 },  .{ "MUT", 240 },   .{ "MVT", 300 },   .{ "MYT", 480 },   .{ "NFT", -210 },
    .{ "NPT", 345 },   .{ "NST", -210 },  .{ "NZST", 720 },  .{ "NZT", 720 },   .{ "PET", -300 },
    .{ "PGT", 600 },   .{ "PHT", 480 },   .{ "PKT", 300 },   .{ "PMST", -180 }, .{ "PONT", 660 },
    .{ "PST", -480 },  .{ "PWT", 540 },   .{ "RET", 240 },   .{ "SAST", 120 },  .{ "SCT", 240 },
    .{ "TAHT", -600 }, .{ "TFT", 300 },   .{ "TJT", 300 },   .{ "TOT", 780 },   .{ "TRUT", 600 },
    .{ "TVT", 720 },   .{ "UCT", 0 },     .{ "UT", 0 },      .{ "UTC", 0 },     .{ "UYT", -180 },
    .{ "UZT", 300 },   .{ "VUT", 660 },   .{ "WAKT", 720 },  .{ "WAST", 420 },  .{ "WAT", 60 },
    .{ "WET", 0 },     .{ "WFT", 720 },   .{ "WGT", -180 },  .{ "XJT", 360 },   .{ "YAPT", 600 },
    .{ "Z", 0 },       .{ "ZULU", 0 },
};

const summer = [_]Entry{
    .{ "ACDT", 630 },   .{ "ACSST", 630 }, .{ "ADT", -180 },  .{ "AEDT", 660 },  .{ "AESST", 660 },
    .{ "AKDT", -480 },  .{ "ALMST", 420 }, .{ "AWSST", 540 }, .{ "AZOST", 0 },   .{ "BDST", 120 },
    .{ "BRST", -120 },  .{ "BST", 60 },    .{ "CADT", 630 },  .{ "CDT", -300 },  .{ "CEST", 120 },
    .{ "CETDST", 120 }, .{ "CHADT", 825 }, .{ "CLST", -180 }, .{ "EDT", -240 },  .{ "EEST", 180 },
    .{ "EETDST", 180 }, .{ "EGST", 0 },    .{ "FJST", 780 },  .{ "FNST", -60 },  .{ "IDT", 180 },
    .{ "KDT", 600 },    .{ "KGST", 360 },  .{ "MDT", -360 },  .{ "MEST", 120 },  .{ "MESZ", 120 },
    .{ "METDST", 120 }, .{ "MSD", 240 },   .{ "MUST", 300 },  .{ "NDT", -150 },  .{ "NZDT", 780 },
    .{ "PDT", -420 },   .{ "PKST", 360 },  .{ "PMDT", -120 }, .{ "PYST", -180 }, .{ "SADT", 630 },
    .{ "ULAST", 540 },  .{ "UYST", -120 }, .{ "UZST", 360 },  .{ "WADT", 480 },  .{ "WDT", 540 },
    .{ "WETDST", 60 },  .{ "WGST", -120 }, .{ "YEKST", 360 },
};

const places = [_]struct { []const u8, []const u8 }{
    .{ "AMST", "Asia/Yerevan" },
    .{ "ANAST", "Asia/Anadyr" },
    .{ "ANAT", "Asia/Anadyr" },
    .{ "ARST", "America/Argentina/Buenos_Aires" },
    .{ "ART", "America/Argentina/Buenos_Aires" },
    .{ "AZST", "Asia/Baku" },
    .{ "AZT", "Asia/Baku" },
    .{ "CKT", "Pacific/Rarotonga" },
    .{ "CLT", "America/Santiago" },
    .{ "DAVT", "Antarctica/Davis" },
    .{ "EASST", "Pacific/Easter" },
    .{ "EAST", "Pacific/Easter" },
    .{ "FKST", "Atlantic/Stanley" },
    .{ "FKT", "Atlantic/Stanley" },
    .{ "GEST", "Asia/Tbilisi" },
    .{ "GET", "Asia/Tbilisi" },
    .{ "GYT", "America/Guyana" },
    .{ "IOT", "Indian/Chagos" },
    .{ "IRKST", "Asia/Irkutsk" },
    .{ "IRKT", "Asia/Irkutsk" },
    .{ "KGT", "Asia/Bishkek" },
    .{ "KOST", "Pacific/Kosrae" },
    .{ "KRAST", "Asia/Krasnoyarsk" },
    .{ "KRAT", "Asia/Krasnoyarsk" },
    .{ "LHDT", "Australia/Lord_Howe" },
    .{ "LINT", "Pacific/Kiritimati" },
    .{ "LKT", "Asia/Colombo" },
    .{ "MAGST", "Asia/Magadan" },
    .{ "MAGT", "Asia/Magadan" },
    .{ "MAWT", "Antarctica/Mawson" },
    .{ "MSK", "Europe/Moscow" },
    .{ "NOVST", "Asia/Novosibirsk" },
    .{ "NOVT", "Asia/Novosibirsk" },
    .{ "NUT", "Pacific/Niue" },
    .{ "OMSST", "Asia/Omsk" },
    .{ "OMST", "Asia/Omsk" },
    .{ "PETST", "Asia/Kamchatka" },
    .{ "PETT", "Asia/Kamchatka" },
    .{ "PYT", "America/Asuncion" },
    .{ "SGT", "Asia/Singapore" },
    .{ "TKT", "Pacific/Fakaofo" },
    .{ "TMT", "Asia/Ashgabat" },
    .{ "ULAT", "Asia/Ulaanbaatar" },
    .{ "VET", "America/Caracas" },
    .{ "VLAST", "Asia/Vladivostok" },
    .{ "VLAT", "Asia/Vladivostok" },
    .{ "VOLT", "Europe/Volgograd" },
    .{ "YAKST", "Asia/Yakutsk" },
    .{ "YAKT", "Asia/Yakutsk" },
    .{ "YEKT", "Asia/Yekaterinburg" },
};

test "every abbreviation has a clock" {
    for (names()) |name| for ([_]Sight{ .utc, .local }) |sight| {
        var time_s: i64 = -4_000_000_000;
        while (time_s < 6_000_000_000) : (time_s += 100_000_000) {
            const clock = clockOf(name, time_s, sight).?;
            try std.testing.expect(@abs(clock.offset_s) < 24 * 60 * 60);
        }
    };
    try std.testing.expectEqual(null, clockOf("NOPE", 0, .utc));
}
