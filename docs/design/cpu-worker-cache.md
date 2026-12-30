# CPU traversal by per-part image size

The earlier [transfer experiment](cpu-worker-transfer.md) found repeated
regressions for larger images. Before timing fresh products, restrict
the four-worker rule to a single complex64 spatial image of at most
48 KiB per part. This is the L1 data capacity on the test host. It is
only a proxy for working set, since there are other arrays and cache
users. Keep every other check from #792. No timing informs selection.

Use 8×16×24, 12×16×32 (exactly at capacity), 16×20×24 and 36×40×48.
Test all three axes and both four-part layouts from #798. In two new
processes take 11 rounds, reversing product order in the second process.
Compare with the original team rule and first-listed strips on all 24
products. Report coverage within 5% of the fastest named plan, the
projected savings over 40 calls against strips, and losses above 5%
on changed products against strips and unforced execution separately.
Any repeated loss over 5% on a changed product precludes calling the
guard safe. Keep all measurements. No production dispatch changes.
