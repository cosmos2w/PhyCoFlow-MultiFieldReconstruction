"""Exact additive observer compatibility, without refitting.

The pinned current revisions add empirical reduction and preserve the historical
fair calculations; the pinned query sampler adds condition-group assembly only.
Focused AST and value/gradient regression tests cover those paths. A saved
artifact may contain any combination of these pinned old and new revisions.
Any further source or numerical-backend change requires a new qualification.
"""

_PAIRS = {'pooled': {'family.py': ('d4789b0fca32e648d913e01a5c98f8e70d2985db5e1e88f3838b66f13f72c5ce', '4ba684a380f2dbb9d1878a1d248be5ed775ef77566ecd48f32fb6cf7f1a3bbd8'), 'shape_compute.py': ('4df122f90cafdde1ee5963c81f034d40924adc719332ae7684fd90c30675e945', '64b96bbbede9c822a0b72dfd16f16da46e0ca73b7878647672d17622f22e2f38'), 'query_sampling.py': ('40eecb8c47bce77f995fc2f2304cef7b2c3c29f93f75c9b0dfef0f8ed0182f3c', 'cd578538f403ffe1b08419c78aceee4f637268f4102af831538d0ee81e490d20')}, 'scale': {'family.py': ('d231a54729de23b90fd11c94440f872fc772158d3fe5d6a414da25a437db9e0c', '3f48225a1cdaa4484563fadeb17f407a902e44fa7776e30962599c3910ea94c9'), 'losses.py': ('cd5f15327aeec9e0c9fe353994c844ce155aec68ae702d025e3940a4df7e9186', '9178cafacdba82c2e5d4ebed3f83cb730245d91651d1dd99f1d450da52dd1f1f')}}

# Parent revision before additive compiled Shape component reporting.
_INTERMEDIATE_SHAPE = "8cd0ec1b9f5577af082a91b59c9188fd60cf7e4100bd151955be7c43d3c43531"
_ROUND7_SHAPE = "17befdc10b806ef5e29ff81bc3003bb61c41f21cd546f04034e99a4fbe7792fb"
# Round 8 adds the fixed positional observer. Round 9 records only detached
# score components; tests compare historical/current values, gradients and PH calls.
_ROUND8_SHAPE = "cbee3b54275a7652adb084d5076e7c937b1da80a99e00dbb885c093cf802d7f0"
# Round 10 changes only the explicitly selected mixture; absent declarations
# retain Round 9 values, member gradients and component definitions.
_ROUND9_SHAPE = "16f6e1fb99b0da3d94114585181774e20eea85cdf2b0e76232db2fbc18e6892a"

# Round 11 extracts common arithmetic without changing observer definitions.
_ROUND10_SHAPE = "368bd2edca786ecd11d226c65b22008cbc57a77e786bf1e317bfcaa13436a7ce"

# Native prefit now builds the same ordered diagrams in bounded frame chunks.
_BEFORE_CHUNKED_PREFIT = "21298758ba44f639e848a10950e83e2bc90891640db9c8c9abbf55db142a58bf"


def _compatible(saved, current, key, kind):
    if saved == current:
        return True
    if not isinstance(saved, dict) or not isinstance(current, dict):
        return False
    previous = dict(current)
    now = current.get(key)
    before = saved.get(key)
    if not isinstance(now, dict) or not isinstance(before, dict):
        return False
    altered = dict(now)
    for name, (old_hash, new_hash) in _PAIRS[kind].items():
        allowed = (old_hash, new_hash)
        if kind == "pooled" and name == "shape_compute.py":
            allowed += (_INTERMEDIATE_SHAPE, _ROUND7_SHAPE, _ROUND8_SHAPE, _ROUND9_SHAPE, _ROUND10_SHAPE, _BEFORE_CHUNKED_PREFIT)
        if before.get(name) not in allowed or now.get(name) != new_hash:
            return False
        altered[name] = before[name]
    previous[key] = altered
    return saved == previous

def compatible_pooled_source(saved, current):
    return _compatible(saved, current, "source_sha256", "pooled")

def compatible_scale_source(saved, current):
    return _compatible(saved, current, "sources", "scale")


# Round 13 changes only conditional-State artifact admission and the scalable
# native-grid calibration guard. The State arithmetic and member-draw routing
# are unchanged. Keep the two actual historical combinations explicit: Round 12
# artifacts, and the native SOURCE preparation launched before this loader fix.
_CONDITIONAL_STATE_OLD = "14716801086ecc5464b9f3028ff3de8180a945631e7ab825f5ab764dfd4e94d0"
_CONDITIONAL_STATE_CURRENT = "1014e509e0abe3ba476101a75a7f95c05d01c7c759d802d6f1943c66cc11d0af"
_DRAW_ROUTING_OLD = "a81581c479b4a88bbd9872e1869134661fcf58cf48ab2532cf1cee53b323e2d7"
_DRAW_ROUTING_SCALABLE_GUARD = "d5eec2c8efabc88ba43b8068272ae3b0e6b9face6124bbd0f3f8958966a66616"
# Separate prefit point counts without changing the pinned draw or score.
_DRAW_ROUTING_CURRENT = "8d916d1e909486ef85f635e12683cf54b2b013e2d93fa944fef35171167ec3ff"


def compatible_conditional_state_source(saved, current):
    """Admit only the qualified loader/guard revisions, without changing metadata."""
    if saved == current:
        return True
    if not isinstance(saved, dict) or not isinstance(current, dict):
        return False
    before, now = saved.get("sources"), current.get("sources")
    if not isinstance(before, dict) or not isinstance(now, dict):
        return False
    if now.get("conditional") != _CONDITIONAL_STATE_CURRENT or now.get("draw_routing") not in (
        _DRAW_ROUTING_SCALABLE_GUARD, _DRAW_ROUTING_CURRENT,
    ):
        return False
    if before.get("conditional") == _CONDITIONAL_STATE_OLD:
        if before.get("draw_routing") not in (_DRAW_ROUTING_OLD, _DRAW_ROUTING_SCALABLE_GUARD):
            return False
    elif before.get("conditional") == _CONDITIONAL_STATE_CURRENT:
        if (before.get("draw_routing"), now.get("draw_routing")) != (
            _DRAW_ROUTING_SCALABLE_GUARD, _DRAW_ROUTING_CURRENT,
        ):
            return False
    else:
        return False
    qualified = dict(current)
    qualified_sources = dict(now)
    qualified_sources["conditional"] = before["conditional"]
    qualified_sources["draw_routing"] = before["draw_routing"]
    qualified["sources"] = qualified_sources
    return saved == qualified
