"""Negative control: break the replay (pretend slot[0] is materialised every step) and the test must fail."""
import run_proto as rp
orig = rp.run_def
def broken(L, state, *args):
    L.count.fill_(-1)
    return orig(L, state, *args)
rp.run_def = broken
print("control (should FAIL):", rp.test_case(48, 4, 10, 0, 0.0, False, seed=5))
