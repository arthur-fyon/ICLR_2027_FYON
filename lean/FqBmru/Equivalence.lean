import Mathlib

/-!
# The FQ BMRU reproduces the original BMRU exactly

Formal check of the new Prop. B.4 / Thm. B.5, items (i) and (ii).

* `step_agree`: one time step. If the gate never opens by less than `δ / (2k)` (δ = βhi - βlo),
  the FQ unit and the original unit give the same state, through the map
  `emb α h = (h + α) / 2` of Prop. B.3 (`+α ↦ α`, `-α ↦ 0`).
* `traj_agree`: (i) with a margin, the two trajectories agree at every step,
  for any sequence length.
* `finite_dataset_exact`: (ii) on any finite set of sequences, such a margin
  exists, so the two units are exactly equal on that dataset.
* `candFQ_is_mlp`: the FQ candidate is a ReLU MLP with two hidden layers.
* `readout`: Prop. B.3, the affine change of the next linear layer.

The result is stated for one unit. Units of a layer are independent given
their inputs, so it applies unit by unit. Deeper layers follow from `readout`:
each layer then receives exactly the same input.
Item (iii) (no margin, probabilistic bound) is not formalized here.
-/

noncomputable section

namespace FQBMRU

/-- ReLU. -/
def relu (x : ℝ) : ℝ := max x 0

/-- Original BMRU (Def. B.1), one unit. `hhat` is the candidate and `a` the
pre-threshold, so `β = |a|`. Sets `+α` if `hhat - β > 0`, sets `-α` if
`-hhat - β > 0`, holds otherwise. -/
def bmruStep (α hhat a h : ℝ) : ℝ :=
  if 0 < hhat - |a| then α
  else if 0 < -hhat - |a| then -α
  else h

/-- FQ BMRU (Def. B.2), one unit, with candidate `c`. -/
def fqStep (α βlo βhi c h : ℝ) : ℝ :=
  if βhi < c then α
  else if c < βlo then 0
  else h

/-- The construction: the candidate fed to the FQ unit. -/
def candFQ (μ k hhat a : ℝ) : ℝ :=
  relu (μ + k * relu (hhat - |a|) - k * relu (-hhat - |a|))

/-- State map of Prop. B.3: `+α ↦ α`, `-α ↦ 0`. -/
def emb (α h : ℝ) : ℝ := (h + α) / 2

/-! ## The candidate is a ReLU MLP with two hidden layers -/

theorem abs_eq_relu (x : ℝ) : |x| = relu x + relu (-x) := by
  unfold relu
  rcases le_total 0 x with h | h
  · rw [abs_of_nonneg h, max_eq_left h, max_eq_right (by linarith : -x ≤ 0)]; ring
  · rw [abs_of_nonpos h, max_eq_right h, max_eq_left (by linarith : 0 ≤ -x)]; ring

theorem self_eq_relu (x : ℝ) : x = relu x - relu (-x) := by
  unfold relu
  rcases le_total 0 x with h | h
  · rw [max_eq_left h, max_eq_right (by linarith : -x ≤ 0)]; ring
  · rw [max_eq_right h, max_eq_left (by linarith : 0 ≤ -x)]; ring

/-- Layer 1: `(relu hhat, relu (-hhat), relu a, relu (-a))`, affine in the input.
Layer 2: `(relu u, relu v)`, with `u`, `v` linear in layer 1.
Then the affine map and ReLU of the FQ cell (Eq. 6). -/
theorem candFQ_is_mlp (μ k hhat a : ℝ) :
    candFQ μ k hhat a =
      relu (μ
        + k * relu ((relu hhat - relu (-hhat)) - (relu a + relu (-a)))
        - k * relu (-(relu hhat - relu (-hhat)) - (relu a + relu (-a)))) := by
  unfold candFQ
  rw [← abs_eq_relu a, ← self_eq_relu hhat]

/-! ## Value of the candidate in the three cases -/

theorem cand_set (μ k u v : ℝ) (hμ : 0 < μ) (hk : 0 < k) (hu : 0 < u) (hv : v ≤ 0) :
    relu (μ + k * relu u - k * relu v) = μ + k * u := by
  have h1 : relu u = u := max_eq_left hu.le
  have h2 : relu v = 0 := max_eq_right hv
  rw [h1, h2]
  have hpos : 0 ≤ μ + k * u - k * 0 := by nlinarith
  unfold relu
  rw [max_eq_left hpos]
  ring

theorem cand_reset_lt (βlo βhi k u v : ℝ) (hlo : 0 < βlo) (hu : u ≤ 0) (hv : 0 < v)
    (hkv : (βhi - βlo) / 2 < k * v) :
    relu ((βlo + βhi) / 2 + k * relu u - k * relu v) < βlo := by
  have h1 : relu u = 0 := max_eq_right hu
  have h2 : relu v = v := max_eq_left hv.le
  rw [h1, h2]
  unfold relu
  exact max_lt (by linarith) hlo

theorem cand_hold (μ k u v : ℝ) (hμ : 0 ≤ μ) (hu : u ≤ 0) (hv : v ≤ 0) :
    relu (μ + k * relu u - k * relu v) = μ := by
  have h1 : relu u = 0 := max_eq_right hu
  have h2 : relu v = 0 := max_eq_right hv
  rw [h1, h2]
  have hpos : 0 ≤ μ + k * 0 - k * 0 := by linarith
  unfold relu
  rw [max_eq_left hpos]
  ring

/-! ## The FQ unit in the three cases -/

theorem fq_set (α βlo βhi c h : ℝ) (hc : βhi < c) : fqStep α βlo βhi c h = α := by
  unfold fqStep
  rw [ite_eq_left hc]

theorem fq_reset (α βlo βhi c h : ℝ) (hlohi : βlo < βhi) (hc : c < βlo) :
    fqStep α βlo βhi c h = 0 := by
  have hn : ¬ βhi < c := not_lt.mpr (by linarith)
  unfold fqStep
  rw [ite_eq_right hn, ite_eq_left hc]

theorem fq_hold (α βlo βhi c h : ℝ) (h1 : c ≤ βhi) (h2 : βlo ≤ c) :
    fqStep α βlo βhi c h = h := by
  unfold fqStep
  rw [ite_eq_right (not_lt.mpr h1), ite_eq_right (not_lt.mpr h2)]

/-! ## One time step -/

/-- If no gate opens by less than `δ / (2k)` (written `δ / 2 < k * u`, no division),
the FQ unit and the original unit agree through `emb`. -/
theorem step_agree (α βlo βhi k hhat a h : ℝ)
    (hlo : 0 < βlo) (hlohi : βlo < βhi) (hk : 0 < k)
    (hu : hhat - |a| ≤ 0 ∨ (βhi - βlo) / 2 < k * (hhat - |a|))
    (hv : -hhat - |a| ≤ 0 ∨ (βhi - βlo) / 2 < k * (-hhat - |a|)) :
    fqStep α βlo βhi (candFQ ((βlo + βhi) / 2) k hhat a) (emb α h)
      = emb α (bmruStep α hhat a h) := by
  have habs : 0 ≤ |a| := abs_nonneg a
  have hμ : 0 < (βlo + βhi) / 2 := by linarith
  unfold candFQ bmruStep
  by_cases h1 : 0 < hhat - |a|
  · -- the original unit sets to +α, the FQ unit sets to α
    have hv0 : -hhat - |a| ≤ 0 := by linarith
    have hku : (βhi - βlo) / 2 < k * (hhat - |a|) := hu.resolve_left (not_le.mpr h1)
    have hgt : βhi < (βlo + βhi) / 2 + k * (hhat - |a|) := by linarith
    rw [cand_set _ _ _ _ hμ hk h1 hv0, fq_set α βlo βhi _ (emb α h) hgt, ite_eq_left h1]
    unfold emb
    ring
  · have hu0 : hhat - |a| ≤ 0 := not_lt.mp h1
    by_cases h2 : 0 < -hhat - |a|
    · -- the original unit sets to -α, the FQ unit resets to 0
      have hkv : (βhi - βlo) / 2 < k * (-hhat - |a|) := hv.resolve_left (not_le.mpr h2)
      have hlt := cand_reset_lt βlo βhi k (hhat - |a|) (-hhat - |a|) hlo hu0 h2 hkv
      rw [fq_reset α βlo βhi _ (emb α h) hlohi hlt, ite_eq_right h1, ite_eq_left h2]
      unfold emb
      ring
    · -- both units hold
      have hv0 : -hhat - |a| ≤ 0 := not_lt.mp h2
      have hc := cand_hold ((βlo + βhi) / 2) k (hhat - |a|) (-hhat - |a|) hμ.le hu0 hv0
      have hh1 : (βlo + βhi) / 2 ≤ βhi := by linarith
      have hh2 : βlo ≤ (βlo + βhi) / 2 := by linarith
      rw [hc, fq_hold α βlo βhi _ (emb α h) hh1 hh2, ite_eq_right h1, ite_eq_right h2]

/-! ## (i) With a margin: exact equality at every step -/

/-- State of the original unit after `t` steps. -/
def bmruTraj (α : ℝ) (hhat a : ℕ → ℝ) (h0 : ℝ) : ℕ → ℝ
  | 0 => h0
  | t + 1 => bmruStep α (hhat t) (a t) (bmruTraj α hhat a h0 t)

/-- State of the FQ unit after `t` steps. -/
def fqTraj (α βlo βhi k : ℝ) (hhat a : ℕ → ℝ) (h0 : ℝ) : ℕ → ℝ
  | 0 => h0
  | t + 1 => fqStep α βlo βhi (candFQ ((βlo + βhi) / 2) k (hhat t) (a t))
      (fqTraj α βlo βhi k hhat a h0 t)

theorem traj_agree (α βlo βhi k : ℝ) (hhat a : ℕ → ℝ) (h0 : ℝ) (T : ℕ)
    (hlo : 0 < βlo) (hlohi : βlo < βhi) (hk : 0 < k)
    (hm : ∀ t < T,
      (hhat t - |a t| ≤ 0 ∨ (βhi - βlo) / 2 < k * (hhat t - |a t|)) ∧
      (-hhat t - |a t| ≤ 0 ∨ (βhi - βlo) / 2 < k * (-hhat t - |a t|))) :
    ∀ t ≤ T, fqTraj α βlo βhi k hhat a (emb α h0) t = emb α (bmruTraj α hhat a h0 t) := by
  intro t
  induction t with
  | zero => intro _; simp [fqTraj, bmruTraj]
  | succ n ih =>
    intro hn
    have hn' : n < T := Nat.lt_of_succ_le hn
    simp only [fqTraj, bmruTraj]
    rw [ih (le_of_lt hn')]
    exact step_agree α βlo βhi k (hhat n) (a n) _ hlo hlohi hk (hm n hn').1 (hm n hn').2

/-- The margin of the paper: if `m = |hhat| - |a|` is either `≤ 0` or `≥ γ`, and
`δ / 2 < k γ`, the hypotheses of `step_agree` hold. -/
theorem margin_uv (hhat a γ k σ : ℝ) (hk : 0 < k) (hγ : σ < k * γ)
    (hm : |hhat| - |a| ≤ 0 ∨ γ ≤ |hhat| - |a|) :
    (hhat - |a| ≤ 0 ∨ σ < k * (hhat - |a|)) ∧
    (-hhat - |a| ≤ 0 ∨ σ < k * (-hhat - |a|)) := by
  have h1 : hhat ≤ |hhat| := le_abs_self hhat
  have h2 : -hhat ≤ |hhat| := neg_le_abs hhat
  have ha : 0 ≤ |a| := abs_nonneg a
  rcases hm with hm | hm
  · exact ⟨Or.inl (by linarith), Or.inl (by linarith)⟩
  · constructor
    · by_cases hs : 0 ≤ hhat
      · right
        rw [abs_of_nonneg hs] at hm
        nlinarith [mul_nonneg hk.le (sub_nonneg.mpr hm)]
      · left
        linarith
    · by_cases hs : hhat ≤ 0
      · right
        rw [abs_of_nonpos hs] at hm
        nlinarith [mul_nonneg hk.le (sub_nonneg.mpr hm)]
      · left
        linarith

/-! ## (ii) Finite datasets: a margin always exists -/

/-- The margin is the smallest positive element. -/
theorem exists_margin (s : Finset ℝ) : ∃ γ > 0, ∀ m ∈ s, m ≤ 0 ∨ γ ≤ m := by
  classical
  by_cases h : (s.filter (fun m => 0 < m)).Nonempty
  · have hmin : 0 < (s.filter (fun m => 0 < m)).min' h :=
      (Finset.mem_filter.mp (Finset.min'_mem _ h)).2
    refine ⟨(s.filter (fun m => 0 < m)).min' h, hmin, ?_⟩
    intro m hm
    by_cases hpos : 0 < m
    · right
      have hmf : m ∈ s.filter (fun m => 0 < m) := Finset.mem_filter.mpr ⟨hm, hpos⟩
      exact Finset.min'_le _ m hmf
    · left
      linarith
  · refine ⟨1, one_pos, ?_⟩
    intro m hm
    by_cases hpos : 0 < m
    · exact (h ⟨m, Finset.mem_filter.mpr ⟨hm, hpos⟩⟩).elim
    · left
      linarith

/-- (ii) For `n` sequences of length `T`, there is a margin `γ > 0` such that, for
every `k` with `δ / 2 < k γ`, the FQ unit equals the original unit on every sequence
and at every step. -/
theorem finite_dataset_exact (n T : ℕ) (α βlo βhi : ℝ)
    (hhat a : Fin n → ℕ → ℝ) (h0 : Fin n → ℝ)
    (hlo : 0 < βlo) (hlohi : βlo < βhi) :
    ∃ γ > 0, ∀ k : ℝ, 0 < k → (βhi - βlo) / 2 < k * γ →
      ∀ j : Fin n, ∀ t ≤ T,
        fqTraj α βlo βhi k (hhat j) (a j) (emb α (h0 j)) t
          = emb α (bmruTraj α (hhat j) (a j) (h0 j) t) := by
  classical
  obtain ⟨γ, hγ, hmar⟩ := exists_margin
    ((Finset.univ : Finset (Fin n × Fin T)).image
      (fun p => |hhat p.1 p.2| - |a p.1 p.2|))
  refine ⟨γ, hγ, ?_⟩
  intro k hk hkγ j
  apply traj_agree α βlo βhi k (hhat j) (a j) (h0 j) T hlo hlohi hk
  intro t ht
  apply margin_uv _ _ γ k _ hk hkγ
  apply hmar
  exact Finset.mem_image.mpr ⟨(j, ⟨t, ht⟩), Finset.mem_univ _, rfl⟩

/-! ## Prop. B.3: the next linear layer -/

theorem readout (W b α h : ℝ) : W * h + b = (2 * W) * emb α h + (b - W * α) := by
  unfold emb
  ring

end FQBMRU

end

-- Only the standard axioms should appear (propext, Classical.choice, Quot.sound).
#print axioms FQBMRU.finite_dataset_exact
#print axioms FQBMRU.candFQ_is_mlp
#print axioms FQBMRU.readout
