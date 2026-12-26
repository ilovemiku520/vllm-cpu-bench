import Std

/- Lean 4.19.0. Run with lean Timing.lean.
   Inputs are the wall-clock samples in nanoseconds from each MEASURED record.
   These checks cover medians, direction and rounding on the supplied samples.
   They do not establish the observations, causation or future performance. -/

set_option maxHeartbeats 4000000
set_option maxRecDepth 10000

def insertNum (x : Nat) : List Nat → List Nat
  | [] => [x]
  | y :: ys => if x ≤ y then x :: y :: ys else y :: insertNum x ys

def ordered : List Nat → List Nat
  | [] => []
  | x :: xs => insertNum x (ordered xs)

theorem insert_perm (x : Nat) (xs : List Nat) :
    List.Perm (insertNum x xs) (x :: xs) := by
  induction xs with
  | nil => exact List.Perm.refl _
  | cons y ys ih =>
    rw [insertNum]
    split
    · exact List.Perm.refl _
    · exact (List.Perm.cons y ih).trans (List.Perm.swap _ _ _)

theorem insert_sorted (x : Nat) (xs : List Nat)
    (h : xs.Pairwise (· ≤ ·)) : (insertNum x xs).Pairwise (· ≤ ·) := by
  induction xs with
  | nil => simp [insertNum]
  | cons y ys ih =>
    have hy := List.pairwise_cons.mp h
    rw [insertNum]
    split
    · rename_i hxy
      refine List.pairwise_cons.mpr ⟨?_, h⟩
      intro z hz
      rcases List.mem_cons.mp hz with rfl | hz
      · exact hxy
      · exact Nat.le_trans hxy (hy.1 z hz)
    · rename_i hxy
      refine List.pairwise_cons.mpr ⟨?_, ih hy.2⟩
      intro z hz
      rcases List.mem_cons.mp ((insert_perm x ys).mem_iff.mp hz) with rfl | hz
      · exact Nat.le_of_not_ge hxy
      · exact hy.1 z hz

theorem ordered_ok (xs : List Nat) :
    (ordered xs).Perm xs ∧ (ordered xs).Pairwise (· ≤ ·) := by
  induction xs with
  | nil => simp [ordered]
  | cons x xs ih =>
    exact ⟨(insert_perm x (ordered xs)).trans (List.Perm.cons x ih.1),
      insert_sorted x (ordered xs) ih.2⟩

#print axioms ordered_ok

-- Sum of the middle two entries for even n, twice the middle for odd n.
def twiceMedian (xs : List Nat) : Nat :=
  let ys := ordered xs
  (ys[(xs.length - 1) / 2]?).getD 0 + (ys[xs.length / 2]?).getD 0

-- Round twice a duration in ns to the nearest tenth of a millisecond.
def tenthsMs (twiceNs : Nat) : Nat := (twiceNs + 100000) / 200000

-- Original and patched medians in tenths of a ms, then relative change
-- in tenths of a percent of the unrounded original. Positive means lower.
def summary (before after : List Nat) : Nat × Nat × Int :=
  let a := twiceMedian before
  let b := twiceMedian after
  let d := (2000 * (a - b + (b - a)) + a) / (2 * a)
  (tenthsMs a, tenthsMs b, if b ≤ a then (d : Int) else -(d : Int))

def readings (a1 b1 b2 a2 : List Nat) :=
  (summary (a1 ++ a2) (b1 ++ b2), summary a1 b1, summary a2 b2)

-- GitHub Actions job 160767182549 in ilovemiku520/vllm-cpu-bench.
-- Each result lists pooled, first pair and reversed pair respectively.

theorem first_suffix :
  readings
    [2552783191, 2555413250, 2540537119, 2547445380, 2568138559, 2552646554, 2562570673]
    [2183126136, 2205586993, 2209489561, 2194175767, 2251186519, 2173207698, 2212632752]
    [2176490959, 2189109177, 2215400348, 2152757914, 2165042106, 2163407171, 2201097444]
    [2561347023, 2600360326, 2573038932, 2548670226, 2574263362, 2548268242, 2602843352] =
  ((25584, 21916, 143), (25528, 22056, 136), (25730, 21765, 154)) := by decide +kernel

#print axioms first_suffix

theorem first_dense :
  readings
    [2567884037, 2532203774, 2532090126, 2549653526, 2548824535, 2556330258, 2564335546]
    [2565491433, 2554002293, 2531637212, 2577338321, 2554249953, 2546110153, 2553144367]
    [2548715467, 2585855660, 2557996194, 2546188125, 2522950189, 2596289396, 2542164921]
    [2573184965, 2592688040, 2568065853, 2587693043, 2572968084, 2602962965, 2586930785] =
  ((25680, 25536, 6), (25497, 25540, -2), (25869, 25487, 15)) := by decide +kernel

#print axioms first_dense

theorem first_generate :
  readings
    [2069414395, 2054738874, 2055580906, 2079181747, 2058828963, 2059942337, 2032088632]
    [2078664056, 2058161786, 2046178809, 2069455426, 2068494394, 2094340322, 2098729935]
    [2048981018, 2054943935, 2051833621, 2078977691, 2048068168, 2099900056, 2054507558]
    [2073357024, 2061147824, 2064556222, 2083222124, 2070384942, 2068226872, 2106055449] =
  ((20664, 20633, 1), (20588, 20695, -5), (20704, 20545, 8)) := by decide +kernel

#print axioms first_generate

theorem first_mixed :
  readings
    [888199824, 909751543, 823156875, 820758212, 850291485, 834443964, 882178756]
    [899157919, 819291760, 887302055, 890271342, 903277812, 874584076, 926945937]
    [828483150, 806471260, 887111951, 883108968, 884978755, 887715086, 867499407]
    [880799408, 889067907, 884286587, 913110914, 909668704, 895391897, 895603229] =
  ((8862, 8860, 0), (8503, 8903, -47), (8954, 8831, 14)) := by decide +kernel

#print axioms first_mixed

theorem first_boundary :
  readings
    [1270033501, 1245339801, 1247127907, 1254666093, 1271090142, 1276148599, 1276416130]
    [1138578951, 1152440116, 1126626089, 1132929685, 1164110458, 1158135505, 1154011393]
    [1141772809, 1150245100, 1142032047, 1135450303, 1152639459, 1145514744, 1152179429]
    [1288238525, 1286277717, 1272664467, 1253145742, 1273712006, 1272817470, 1267091918] =
  ((12719, 11479, 97), (12700, 11524, 93), (12728, 11455, 100)) := by decide +kernel

#print axioms first_boundary

-- GitHub Actions job 160773569222 in ilovemiku520/vllm-cpu-bench.
-- Each result lists pooled, first pair and reversed pair respectively.

theorem second_suffix :
  readings
    [3987643676, 4021142437, 3943337933, 3965322229, 3992643438, 3990124441, 3951565531]
    [3355965435, 3383158440, 3332819038, 3353137638, 3326564638, 3384905762, 3368816425]
    [3322048090, 3379557173, 3353701127, 3336563144, 3324958044, 3350549072, 3378024996]
    [3973278467, 3965803308, 3975086679, 3963199493, 4029971976, 4030162390, 3960501235] =
  ((39742, 33534, 156), (39876, 33560, 158), (39733, 33505, 157)) := by decide +kernel

#print axioms second_suffix

theorem second_dense :
  readings
    [3961425661, 3976432729, 3985602716, 3985646154, 3976008625, 3980781359, 3938143063]
    [4004655934, 3933057317, 3988361997, 3963191155, 3943608186, 3983924089, 3952271421]
    [3948953240, 3958421239, 3950941448, 3982629728, 3996728284, 3980062620, 3960774140]
    [3966547566, 3992683889, 3987571495, 3976504512, 3933520159, 4000012187, 3968089489] =
  ((39765, 39620, 4), (39764, 39632, 3), (39765, 39608, 4)) := by decide +kernel

#print axioms second_dense

theorem second_generate :
  readings
    [3242230809, 3229302895, 3257112793, 3285939277, 3255700852, 3254390143, 3233991162]
    [3205986674, 3214179768, 3267016228, 3224631784, 3244331818, 3235148441, 3224580402]
    [3237918389, 3220303997, 3226736589, 3259682759, 3216356909, 3251086283, 3220484022]
    [3208129592, 3230202226, 3221473206, 3241345094, 3243905525, 3267403613, 3236283887] =
  ((32418, 32257, 5), (32544, 32246, 9), (32363, 32267, 3)) := by decide +kernel

#print axioms second_generate

theorem second_mixed :
  readings
    [1733118541, 1722996196, 1748472683, 1723087248, 1742510446, 1734891434, 1730688046]
    [1610315927, 1636491617, 1635412959, 1590675736, 1608805164, 1606150440, 1629922087]
    [1596613307, 1603618015, 1639378594, 1598314437, 1612521132, 1616599007, 1605613396]
    [1731256075, 1735249674, 1741468747, 1732988865, 1732908507, 1743443019, 1724051570] =
  ((17331, 16096, 71), (17331, 16103, 71), (17330, 16056, 74)) := by decide +kernel

#print axioms second_mixed

theorem second_boundary :
  readings
    [1258532951, 1250473439, 1286740573, 1273784903, 1233550551, 1238089034, 1237396863]
    [1111681386, 1109597083, 1105725428, 1122392112, 1120344982, 1110153725, 1106629167]
    [1127591740, 1122553374, 1114494551, 1147955295, 1143381374, 1122408622, 1126530974]
    [1261106379, 1265159854, 1254690283, 1257400444, 1258017826, 1244723512, 1288549945] =
  ((12577, 11214, 108), (12505, 11102, 112), (12580, 11265, 105)) := by decide +kernel

#print axioms second_boundary

-- Per side of A1/B1/B2/A2, each leg uses two warmups and seven timed calls.
theorem samplesPerCase :
    ((List.range 9).drop 2).length = 7 ∧ 7 + 7 = (14 : Nat) := by decide

#print axioms samplesPerCase
