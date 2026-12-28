//! The English stemmer of Snowball, also known as Porter 2: `running`, `runs` and `run` have the
//! stem `run`. It is the one that PostgreSQL uses, so the words of a text are the same in both.
//!
//! https://snowballstem.org/algorithms/english/stemmer.html describes it. R1 is the part behind the
//! first consonant that follows a vowel, and R2 is the same within R1. The steps below take or
//! change an ending that lies in one of them.

const std = @import("std");
const assert = std.debug.assert;

/// Longer words keep their form.
pub const length_max = 1000;

pub const Buffer = [length_max + 2]u8;

/// The stem of a word in small letters. It is a part of `buffer`, or the word itself.
pub fn stem(buffer: *Buffer, word: []const u8) []const u8 {
    if (word.len > length_max or characterCount(word) < 3) return word;
    if (irregular.get(word)) |own| return own;
    var self: Word = .init(buffer, word);
    self.takeApostrophe();
    self.takePlural();
    if (unchanged_after_plural.has(self.text())) return self.text();
    self.takePast();
    self.turnY();
    self.shorten(&step_2);
    self.shorten(&step_3);
    self.takeSuffix();
    self.takeLastLetter();
    for (self.text()) |*letter| {
        if (letter.* == 'Y') letter.* = 'y';
    }
    return self.text();
}

/// Words that the steps would change, and what to do with them.
const irregular = std.StaticStringMap([]const u8).initComptime(.{
    .{ "skis", "ski" },      .{ "skies", "sky" },    .{ "dying", "die" },
    .{ "lying", "lie" },     .{ "tying", "tie" },    .{ "idly", "idl" },
    .{ "gently", "gentl" },  .{ "ugly", "ugli" },    .{ "early", "earli" },
    .{ "only", "onli" },     .{ "singly", "singl" }, .{ "sky", "sky" },
    .{ "news", "news" },     .{ "howe", "howe" },    .{ "atlas", "atlas" },
    .{ "cosmos", "cosmos" }, .{ "bias", "bias" },    .{ "andes", "andes" },
});

const unchanged_after_plural = std.StaticStringMap(void).initComptime(.{
    .{"inning"},  .{"outing"},  .{"canning"}, .{"herring"},
    .{"earring"}, .{"proceed"}, .{"exceed"},  .{"succeed"},
});

/// An ending, and what stands there instead.
const Change = struct { []const u8, []const u8 };

const step_2 = [_]Change{
    .{ "ization", "ize" }, .{ "ational", "ate" }, .{ "fulness", "ful" }, .{ "ousness", "ous" },
    .{ "iveness", "ive" }, .{ "tional", "tion" }, .{ "biliti", "ble" },  .{ "lessli", "less" },
    .{ "entli", "ent" },   .{ "ation", "ate" },   .{ "alism", "al" },    .{ "aliti", "al" },
    .{ "ousli", "ous" },   .{ "iviti", "ive" },   .{ "fulli", "ful" },   .{ "enci", "ence" },
    .{ "anci", "ance" },   .{ "abli", "able" },   .{ "izer", "ize" },    .{ "ator", "ate" },
    .{ "alli", "al" },     .{ "bli", "ble" },     .{ "ogi", "og" },      .{ "li", "" },
};

const step_3 = [_]Change{
    .{ "ational", "ate" }, .{ "tional", "tion" }, .{ "alize", "al" }, .{ "icate", "ic" },
    .{ "iciti", "ic" },    .{ "ative", "" },      .{ "ical", "ic" },  .{ "ness", "" },
    .{ "ful", "" },
};

/// Longer ones come before those that they end with.
const step_4 = [_][]const u8{
    "ement", "ance", "ence", "able", "ible", "ment", "ant", "ent", "ism",
    "ate",   "iti",  "ous",  "ive",  "ize",  "ion",  "al",  "er",  "ic",
};

/// Letters beyond ASCII are consonants of more than one byte.
fn characterCount(word: []const u8) usize {
    var count: usize = 0;
    for (word) |byte| count += @intFromBool(!isContinuation(byte));
    return count;
}

fn isContinuation(byte: u8) bool {
    return byte & 0xc0 == 0x80;
}

const Word = struct {
    buffer: *Buffer,
    end: usize,
    r1: usize,
    r2: usize,

    fn init(buffer: *Buffer, word: []const u8) Word {
        const start = @intFromBool(word[0] == '\'');
        @memcpy(buffer[0 .. word.len - start], word[start..]);
        var self: Word = .{ .buffer = buffer, .end = word.len - start, .r1 = 0, .r2 = 0 };
        // A y that is a consonant is a Y until the end.
        for (self.text(), 0..) |*letter, i| {
            if (letter.* == 'y' and (i == 0 or isVowel(self.buffer[i - 1]))) letter.* = 'Y';
        }
        self.r1 = for ([_][]const u8{ "gener", "commun", "arsen" }) |start_text| {
            if (std.mem.startsWith(u8, self.text(), start_text)) break start_text.len;
        } else self.regionAfter(0);
        self.r2 = self.regionAfter(self.r1);
        return self;
    }

    fn text(self: *const Word) []u8 {
        return self.buffer[0..self.end];
    }

    /// Where the text behind the first vowel and the next consonant begins.
    fn regionAfter(self: *const Word, start: usize) usize {
        var i = start;
        while (i < self.end and !isVowel(self.buffer[i])) i += 1;
        while (i < self.end and isVowel(self.buffer[i])) i += 1;
        if (i < self.end) i += 1;
        while (i < self.end and isContinuation(self.buffer[i])) i += 1;
        return i;
    }

    fn isVowel(letter: u8) bool {
        return switch (letter) {
            'a', 'e', 'i', 'o', 'u', 'y' => true,
            else => false,
        };
    }

    fn endsWith(self: *const Word, ending: []const u8) bool {
        return std.mem.endsWith(u8, self.text(), ending);
    }

    fn isIn(self: *const Word, region: usize, ending: []const u8) bool {
        return self.end - ending.len >= region;
    }

    fn replace(self: *Word, ending: []const u8, new: []const u8) void {
        assert(self.endsWith(ending));
        const start = self.end - ending.len;
        @memcpy(self.buffer[start..][0..new.len], new);
        self.end = start + new.len;
    }

    fn hasVowelBefore(self: *const Word, end: usize) bool {
        for (self.buffer[0..end]) |letter| if (isVowel(letter)) return true;
        return false;
    }

    /// Whether the word ends with a consonant, a vowel and a consonant that is no w, x or Y, or if
    /// it is a vowel and a consonant alone.
    fn endsWithShortSyllable(self: *const Word) bool {
        const all = self.text();
        var last = all.len -| 1;
        while (last > 0 and isContinuation(all[last])) last -= 1;
        if (last == 0 or isVowel(all[last]) or !isVowel(all[last - 1])) return false;
        if (last == 1) return true;
        if (all[last] == 'w' or all[last] == 'x' or all[last] == 'Y') return false;
        return !isVowel(all[last - 2]);
    }

    fn isShort(self: *const Word) bool {
        return self.r1 >= self.end and self.endsWithShortSyllable();
    }

    // ── The steps ──

    fn takeApostrophe(self: *Word) void {
        for ([_][]const u8{ "'s'", "'s", "'" }) |ending| {
            if (self.endsWith(ending)) return self.replace(ending, "");
        }
    }

    fn takePlural(self: *Word) void {
        if (self.endsWith("sses")) return self.replace("sses", "ss");
        if (self.endsWith("ied") or self.endsWith("ies")) {
            const before = self.text()[0 .. self.end - "ied".len];
            self.end -= if (characterCount(before) > 1) 2 else 1;
            return;
        }
        if (!self.endsWith("s") or self.endsWith("us") or self.endsWith("ss")) return;
        if (self.end >= 2 and self.hasVowelBefore(self.end - 2)) self.end -= 1;
    }

    fn takePast(self: *Word) void {
        for ([_][]const u8{ "eedly", "eed" }) |ending| {
            if (!self.endsWith(ending)) continue;
            if (self.isIn(self.r1, ending)) self.replace(ending, "ee");
            return;
        }
        for ([_][]const u8{ "ingly", "edly", "ing", "ed" }) |ending| {
            if (!self.endsWith(ending)) continue;
            if (!self.hasVowelBefore(self.end - ending.len)) return;
            self.replace(ending, "");
            break;
        } else return;
        if (self.endsWith("at") or self.endsWith("bl") or self.endsWith("iz")) return self.add('e');
        if (self.endsWithDouble()) {
            self.end -= 1;
        } else if (self.isShort()) self.add('e');
    }

    fn add(self: *Word, letter: u8) void {
        self.buffer[self.end] = letter;
        self.end += 1;
    }

    fn endsWithDouble(self: *const Word) bool {
        if (self.end < 2) return false;
        const last = self.buffer[self.end - 1];
        if (self.buffer[self.end - 2] != last) return false;
        return std.mem.findScalar(u8, "bdfgmnprt", last) != null;
    }

    /// `happy` becomes `happi`, but not `say` or `by`.
    fn turnY(self: *Word) void {
        if (self.end < 3) return;
        const last = &self.buffer[self.end - 1];
        if (last.* != 'y' and last.* != 'Y') return;
        if (!isVowel(self.buffer[self.end - 2])) last.* = 'i';
    }

    fn shorten(self: *Word, changes: []const Change) void {
        for (changes) |change| {
            const ending, const new = change;
            if (!self.endsWith(ending)) continue;
            if (!self.isIn(self.r1, ending)) return;
            const before = self.buffer[0 .. self.end - ending.len];
            if (std.mem.eql(u8, ending, "ogi") and !std.mem.endsWith(u8, before, "l")) return;
            if (std.mem.eql(u8, ending, "li")) {
                if (before.len == 0) return;
                if (std.mem.findScalar(u8, "cdeghkmnrt", before[before.len - 1]) == null) return;
            }
            if (std.mem.eql(u8, ending, "ative") and !self.isIn(self.r2, ending)) return;
            return self.replace(ending, new);
        }
    }

    fn takeSuffix(self: *Word) void {
        for (step_4) |ending| {
            if (!self.endsWith(ending)) continue;
            if (!self.isIn(self.r2, ending)) return;
            if (std.mem.eql(u8, ending, "ion")) {
                const before = self.buffer[0 .. self.end - ending.len];
                if (before.len == 0) return;
                const last = before[before.len - 1];
                if (last != 's' and last != 't') return;
            }
            return self.replace(ending, "");
        }
    }

    fn takeLastLetter(self: *Word) void {
        if (self.endsWith("e")) {
            const is_in_r1 = self.isIn(self.r1, "e");
            if (self.isIn(self.r2, "e")) {
                self.end -= 1;
            } else if (is_in_r1) {
                self.end -= 1;
                if (self.endsWithShortSyllable()) self.end += 1;
            }
        } else if (self.endsWith("ll") and self.isIn(self.r2, "l")) self.end -= 1;
    }
};

// ── Tests ──

test "stems of words, as PostgreSQL has them" {
    for ([_]struct { []const u8, []const u8 }{
        .{ "consistency", "consist" }, .{ "knackeries", "knackeri" }, .{ "skies", "sky" },
        .{ "dying", "die" },           .{ "running", "run" },         .{ "hopping", "hop" },
        .{ "hoping", "hope" },         .{ "generously", "generous" }, .{ "national", "nation" },
        .{ "relational", "relat" },    .{ "happily", "happili" },     .{ "proceed", "proceed" },
        .{ "earring", "earring" },     .{ "controlling", "control" }, .{ "caresses", "caress" },
        .{ "abilities", "abil" },      .{ "agreed", "agre" },         .{ "feed", "feed" },
        .{ "says", "say" },            .{ "communism", "communism" }, .{ "exceedingly", "exceed" },
        .{ "naïveté's", "naïveté" },
        .{ "feüe", "feüe" },
        .{ "éies", "éie" },
        .{ "by", "by" },
        .{ "é", "é" },
        .{ "검색", "검색" },
    }) |case| {
        const word, const expected = case;
        // SAFETY: `stem` writes what it gives back.
        var buffer: Buffer = undefined;
        try std.testing.expectEqualStrings(expected, stem(&buffer, word));
    }
}

test "words of any bytes have a stem that is no longer" {
    var random_state: std.Random.DefaultPrng = .init(std.testing.random_seed);
    const random = random_state.random();
    const letters = "aeiouybdgilnrst'YE\x80\xc3\xa9";
    // SAFETY: the loop writes the part of the word that it uses.
    var word: [length_max + 20]u8 = undefined;
    for (0..20_000) |i| {
        const length_limit: usize = if (i % 100 == 0) word.len else 12;
        const own = word[0..random.uintAtMost(usize, length_limit)];
        for (own) |*byte| byte.* = letters[random.uintLessThan(usize, letters.len)];
        // SAFETY: `stem` writes what it gives back.
        var buffer: Buffer = undefined;
        try std.testing.expect(stem(&buffer, own).len <= own.len + 1);
    }
}
