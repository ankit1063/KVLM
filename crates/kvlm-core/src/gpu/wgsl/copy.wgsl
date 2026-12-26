// Drafting by copying. When the end of the text has appeared before, propose what followed it
// then, and skip the drafter. The idea is from Strata's suffix drafter (MIT, see README); this
// version searches the whole context by brute force on the GPU, so queued steps need no CPU.
//
// SEARCH   every lane compares the text before one position with the end of the text.
// else     one workgroup writes the draft, and the sizes of all the drafter's dispatches: the
//          planned ones, or zero when a copy was found.
// ALONE    there is no drafter. The CPU asks for a block only when it has seen a repeat, so any
//          match will do. Without one the block still runs, with old tokens as its draft.

@group(0) @binding(0) var<storage, read_write> st: State;
@group(0) @binding(1) var<storage, read_write> history: array<u32>; // the token at every position
// The longest match so far as length << 18 | position; the latest one wins a tie.
@group(0) @binding(2) var<storage, read_write> found: atomic<u32>;

const LONGEST: u32 = 32u;

//#if SEARCH
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let at = id.x + 1u;
    let n = st.past + 1u;
    if (at >= n) { return; }
    var len = 0u;
    while (len < min(at, LONGEST) && history[at - 1u - len] == history[n - 1u - len]) { len++; }
    if (len >= SHORTEST) { atomicMax(&found, (len << 18u) | at); }
}
//#else
@group(0) @binding(3) var<storage, read_write> plan: array<u32>;
@group(0) @binding(4) var<storage, read_write> sizes: array<u32>;

var<workgroup> copying: u32;

@compute @workgroup_size(64)
fn main(@builtin(local_invocation_index) li: u32) {
    if (li == 0u) {
        let best = atomicExchange(&found, 0u);
        let at = best & 0x3ffffu;
        let n = st.past + 1u;
        // After a poor copy only a long match is trusted, until one works out again.
//#if ALONE
        let least = SHORTEST;
        st.n = BLOCK;
//#else
        let least = select(SHORTEST, LONGEST, st.copy_failed != 0u);
//#endif
        copying = select(0u, 1u, best != 0u && (best >> 18u) >= least);
        st.copied = copying;
        if (copying == 1u) {
            // A copy that catches up with the end of the text goes round again.
            for (var i = 1u; i < BLOCK; i++) { st.tokens[i] = history[at + (i - 1u) % (n - at)]; }
            st.n = BLOCK;
        }
    }
    let skip = workgroupUniformLoad(&copying) == 1u;
    for (var i = li; i < arrayLength(&plan); i += 64u) { sizes[i] = select(plan[i], 0u, skip); }
}
//#endif
