/- Integer dot products, prefix sums, requantization and max pooling. -/

theorem RadioProof.zero_add_zero : (0 : Int) + 0 = 0 := rfl

namespace RadioProof

def dot (weights xs : Array Int) (bias : Int) : Int := Id.run do
  let mut acc := bias
  for i in [:weights.size] do
    acc := acc + weights[i]! * xs[i]!
  return acc

structure Requant where
  multiplier : Int
  shift : Nat

def requant (acc : Int) (q : Requant) : Int :=
  let rounded := (acc * q.multiplier + 2 ^ (q.shift - 1)) / (2 ^ q.shift)
  max 0 (min 127 rounded)

def maxPool (xs : Array Int) : Array Int :=
  (Array.range (xs.size / 2)).map fun i => max xs[2*i]! xs[2*i+1]!

/-- Strict comparison retains the first index when scores tie. -/
def argmax (scores : Array Int) : Nat := Id.run do
  let mut best := 0
  for i in [1:scores.size] do
    if scores[i]! > scores[best]! then best := i
  return best

end RadioProof
