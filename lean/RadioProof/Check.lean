/- Accumulator checks, soundness and per-layer width calculations. -/

namespace RadioProof

/-- Carry the current interval and the outermost endpoints seen so far. -/
def prefixBoundsAux (lo hi : Int) : List Int → Int → Int → Int → Int → Int × Int
  | [], _, _, lower, upper => (lower, upper)
  | w :: ws, left, right, lower, upper =>
    let a := w * lo
    let b := w * hi
    let l := left + min a b
    let r := right + max a b
    prefixBoundsAux lo hi ws l r (min lower l) (max upper r)

def prefixBounds (ws : List Int) (bias lo hi : Int) : Int × Int :=
  prefixBoundsAux lo hi ws bias bias bias bias

def checkNeuron (ws : List Int) (bias lo hi : Int) (bits : Nat) : Bool :=
  let bounds := prefixBounds ws bias lo hi
  let limit : Int := 2 ^ (bits - 1)
  decide (0 < bits) && decide (-limit ≤ bounds.1) && decide (bounds.2 < limit)

/-- Signed width includes a sign bit. The negative endpoint may be -2^k. -/
def minWidth (ws : List Int) (bias lo hi : Int) : Nat :=
  let bounds := prefixBounds ws bias lo hi
  let magnitude := max (-bounds.1 - 1).toNat bounds.2.toNat
  if magnitude == 0 then 1 else magnitude.log2 + 2

abbrev Neuron := List Int × Int

def checkLayer (rows : List Neuron) (lo hi : Int) (bits : Nat) : Bool :=
  rows.all fun row => checkNeuron row.1 row.2 lo hi bits

def layerWidth (rows : List Neuron) (lo hi : Int) : Nat :=
  rows.foldl (fun acc row => max acc (minWidth row.1 row.2 lo hi)) 0

end RadioProof
