# Test Your Program Against Power Cuts

A database keeps what it has committed when the power goes. Whether your *program* keeps its promises then is another
question: it may have told a customer of an order before the COMMIT, taken the item from the stock in another
transaction, or asked for a payment and not written that down yet. An ordinary test does not find such a mistake,
because the power never goes in it.

`silica.testing.Machine` is a computer that loses its power. A program that takes `std.Io` runs on it as it is, with its
database and its own files:

```zig
test "what was added is there after a power cut" {
    testing.log_level = .err; // The database warns of each commit that fails.
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    const machine = try silica.testing.Machine.create(testing.allocator, testing.io, tmp.dir, 17);
    defer machine.destroy();

    var added: i64 = 0; // What the program has promised
    machine.cutPowerAfter(100); // changes of files: writes, syncs, new files
    addForever(machine.io(), &added) catch |err| if (!machine.isOff()) return err;
    try machine.restart();
    try testing.expect(try countAdded(machine.io()) >= added);
}
```

`addForever` and `countAdded` are ordinary functions that open `program.db`. When the power is off, everything that
would change a file fails. After `restart`, the files have what a real disk can have after a power cut: all that was
synced, and any part of the rest, sector by sector, in any order.

Nothing depends on the computer that the test really runs on. What the disk loses, the clock and the random numbers all
come from the seed. **So a failure has a number, and the number brings it back**, with a debugger or with more output,
until it is understood.

## An Example

[`examples/shop`](../examples/shop) is a small shop. [`shop.zig`](../examples/shop/shop.zig) is the program: customers
order, the stock goes down, and a payment company is asked for the money. It knows nothing of tests.
[`simulation.zig`](../examples/shop/simulation.zig) has the customers and the company, which go on when the power of the
shop is off, and after each start it looks at what the shop has promised:

- An order that a customer was told of is there.
- What was sold and what is left are together what there was.
- Nobody pays twice, and in the end everybody has paid.

```bash
zig build simulate                      # 200 seeds, a few power cuts in each
zig build simulate -- --seed 17         # one of them, with all that happens
```

The shop can also be built wrong in three ways, to see whether that is found:

```console
$ zig build simulate -- --mistake payment_without_order
start
  order 1: 1 of item 2
  ...
BROKEN: customers have paid 660 instead of 564

The same again: zig build simulate -- --seed 1 --mistake payment_without_order
```

`zig build test-examples` runs some seeds and all three mistakes, and CI runs new seeds each time.

## Your Own Program

- **Take `std.Io` as a parameter**, and use it for files, time and random numbers. Nothing else has to change.
- **Write the world down apart from the program.** What a customer was told or a company has charged stays when the
  power goes, so it belongs to the test and not on the machine.
- **Check after each start**, and once more at the end, when the program could finish all it had begun.
- **Let answers get lost too.** A payment that was made and not confirmed is the harder case.
- **Try a mistake.** A simulation that finds nothing may not look at the right thing.

Relative paths begin in the directory of the machine, and it has no other files. It has no threads and no network:
`io.async` runs a function at once, and what needs more gets an error. A test uses the disk of the real computer
for the files, in the directory given to `create`, and never waits for it.

## With Another Database

The same can be done with SQLite. It asks for its files through a VFS, a table of functions in C, and one on top of
`Machine.io()` is about 130 lines if there is one connection. It found the same kind of mistake in a program like this
one. With silica there is nothing to write, because the database takes the same `std.Io` as the program.

A database that is a server of its own, such as PostgreSQL, cannot run on such a machine.
