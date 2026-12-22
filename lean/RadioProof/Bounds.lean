/- Generic interval bounds for products and partial sums. -/
import RadioProof.Check

namespace RadioProof

def InBox (xs : List Int) (lo hi : Int) : Prop :=
  ∀ x ∈ xs, lo ≤ x ∧ x ≤ hi

def minTerm (lo hi w : Int) := min (w * lo) (w * hi)
def maxTerm (lo hi w : Int) := max (w * lo) (w * hi)

/-- The bias is present even at k = 0. Taking beyond the list gives the full sum. -/
def prefixSum (ws xs : List Int) (b : Int) (k : Nat) : Int :=
  b + ((List.zipWith (· * ·) ws xs).take k).sum

theorem term_mem_range (w lo x hi : Int) (hx : lo ≤ x ∧ x ≤ hi) :
    minTerm lo hi w ≤ w * x ∧ w * x ≤ maxTerm lo hi w := by
  unfold minTerm maxTerm
  by_cases h : 0 ≤ w
  · have := Int.mul_le_mul_of_nonneg_left hx.1 h
    have := Int.mul_le_mul_of_nonneg_left hx.2 h
    omega
  · have hn : w ≤ 0 := by omega
    have := Int.mul_le_mul_of_nonpos_left hn hx.1
    have := Int.mul_le_mul_of_nonpos_left hn hx.2
    omega

theorem prefix_sum_mem_range (ws xs : List Int) (b lo hi : Int) (k : Nat)
    (hlen : xs.length = ws.length) (hx : InBox xs lo hi) :
    b + ((ws.take k).map (minTerm lo hi)).sum ≤ prefixSum ws xs b k ∧
    prefixSum ws xs b k ≤ b + ((ws.take k).map (maxTerm lo hi)).sum := by
  induction ws generalizing xs k with
  | nil => simp [prefixSum]
  | cons w ws ih =>
    cases xs with
    | nil => simp at hlen
    | cons x xs =>
      cases k with
      | zero => simp [prefixSum]
      | succ k =>
        have head := term_mem_range w lo x hi (hx x (by simp))
        have tail := ih xs k (by simpa using hlen)
          (fun y hy => hx y (List.mem_cons_of_mem _ hy))
        simp only [prefixSum, List.zipWith_cons_cons, List.take_succ_cons,
          List.map_cons, List.sum_cons] at tail ⊢
        omega

-- The running extrema enclose both the previous extrema and any later prefix.
private theorem enclose (ws : List Int) (lo hi l r low high : Int) (k : Nat) :
    let p := prefixBoundsAux lo hi ws l r low high
    low ≤ l → r ≤ high → p.1 ≤ low ∧ high ≤ p.2 ∧
    p.1 ≤ l + ((ws.take k).map (minTerm lo hi)).sum ∧
    r + ((ws.take k).map (maxTerm lo hi)).sum ≤ p.2 := by
  induction ws generalizing l r low high k with
  | nil => simp [prefixBoundsAux]; omega
  | cons w ws ih =>
    dsimp only
    intro hl hr
    let a := l + minTerm lo hi w
    let b := r + maxTerm lo hi w
    have next := ih a b (min low a) (max high b) (k - 1) (by omega) (by omega)
    simp only [prefixBoundsAux, minTerm, maxTerm, a, b] at next ⊢
    cases k <;> simp only [List.take_zero, List.map_nil, List.sum_nil, List.take_succ_cons,
      List.map_cons, List.sum_cons, Nat.succ_sub_one, minTerm, maxTerm] at next ⊢ <;> omega

def Fits (bits : Nat) (v : Int) : Prop :=
  -(2 : Int) ^ (bits - 1) ≤ v ∧ v < (2 : Int) ^ (bits - 1)

theorem prefix_enclosed (ws xs : List Int) (b lo hi : Int) (k : Nat)
    (hlen : xs.length = ws.length) (hx : InBox xs lo hi) :
    (prefixBounds ws b lo hi).1 ≤ prefixSum ws xs b k ∧
    prefixSum ws xs b k ≤ (prefixBounds ws b lo hi).2 := by
  have h := prefix_sum_mem_range ws xs b lo hi k hlen hx
  have outer := enclose ws lo hi b b b b k (Int.le_refl _) (Int.le_refl _)
  exact ⟨Int.le_trans outer.2.2.1 h.1, Int.le_trans h.2 outer.2.2.2⟩

theorem check_sound {ws : List Int} {b lo hi : Int} {bits : Nat}
    (ok : checkNeuron ws b lo hi bits = true)
    (xs : List Int) (hlen : xs.length = ws.length) (hx : InBox xs lo hi) (k : Nat) :
    Fits bits (prefixSum ws xs b k) := by
  have h := prefix_enclosed ws xs b lo hi k hlen hx
  simp only [checkNeuron, Bool.and_eq_true] at ok
  unfold Fits
  exact ⟨Int.le_trans (of_decide_eq_true ok.1.2) h.1,
    Int.lt_of_le_of_lt h.2 (of_decide_eq_true ok.2)⟩

def LayerSafe (rows : List Neuron) (lo hi : Int) (bits : Nat) : Prop :=
  ∀ row ∈ rows, ∀ xs : List Int, xs.length = row.1.length → InBox xs lo hi →
    ∀ k : Nat, Fits bits (prefixSum row.1 xs row.2 k)

/-- Certify the exact numeric limits reported by the independent calculator. -/
def checkInterval (rows : List Neuron) (lo hi lower upper : Int) : Bool :=
  rows.all fun row =>
    let p := prefixBounds row.1 row.2 lo hi
    decide (lower ≤ p.1 ∧ p.2 ≤ upper)

def LayerInterval (rows : List Neuron) (lo hi lower upper : Int) : Prop :=
  ∀ row ∈ rows, ∀ xs : List Int, xs.length = row.1.length → InBox xs lo hi →
    ∀ k : Nat, lower ≤ prefixSum row.1 xs row.2 k ∧ prefixSum row.1 xs row.2 k ≤ upper

theorem interval_sound {rows : List Neuron} {lo hi lower upper : Int}
    (ok : checkInterval rows lo hi lower upper = true) :
    LayerInterval rows lo hi lower upper := by
  intro row hr xs hlen hx k
  have cert : lower ≤ (prefixBounds row.1 row.2 lo hi).1 ∧
      (prefixBounds row.1 row.2 lo hi).2 ≤ upper :=
    of_decide_eq_true (List.all_eq_true.mp ok row hr)
  have h := prefix_enclosed row.1 xs row.2 lo hi k hlen hx
  exact ⟨Int.le_trans cert.1 h.1, Int.le_trans h.2 cert.2⟩

theorem layer_sound {rows : List Neuron} {lo hi : Int} {bits : Nat}
    (ok : checkLayer rows lo hi bits = true) : LayerSafe rows lo hi bits := by
  intro row hr
  exact check_sound (List.all_eq_true.mp ok row hr)

def RequantSafe (rows : List Neuron) (lo hi m : Int) : Prop :=
  ∀ row ∈ rows, ∀ xs : List Int, xs.length = row.1.length → InBox xs lo hi →
    ∀ k : Nat, Fits 64 (prefixSum row.1 xs row.2 k * m)

theorem requant_sound {rows : List Neuron} {lo hi m : Int}
    (safe : LayerSafe rows lo hi 32) (hm : 0 < m ∧ m < 2147483648) :
    RequantSafe rows lo hi m := by
  intro row hr xs hlen hx k
  have h := safe row hr xs hlen hx k
  let acc := prefixSum row.1 xs row.2 k
  change -2147483648 ≤ acc ∧ acc < 2147483648 at h
  change -9223372036854775808 ≤ acc * m ∧ acc * m < 9223372036854775808
  have nonneg : 0 ≤ m := by omega
  have low := Int.mul_le_mul_of_nonneg_right h.1 nonneg
  have high := Int.mul_le_mul_of_nonneg_right (Int.le_of_lt h.2) nonneg
  omega

end RadioProof
