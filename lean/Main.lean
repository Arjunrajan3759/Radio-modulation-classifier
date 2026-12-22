import Lean.Data.Json
import RadioProof.Model.Baseline

open Lean RadioProof

/-- T5.3 changes a single final-layer weight in memory. -/
private def mutate (model : Network) : Network :=
  let (ws, bias) := model.output[0]!
  let changed := ws.set! 3 (ws[3]! + 1)
  { model with output := model.output.set! 0 (changed, bias) }

private def asJson (t : Trace) (includeLayers : Bool) : Json :=
  let fields := [("logits", toJson t.dense2), ("argmax", toJson (argmax t.dense2))]
  if includeLayers then
    let layers := Json.mkObj [
      ("conv1", toJson t.conv1), ("conv2", toJson t.conv2), ("conv3", toJson t.conv3),
      ("dense1", toJson t.dense1), ("dense2", toJson t.dense2)]
    Json.mkObj (("activations", layers) :: fields)
  else Json.mkObj fields

def main (args : List String) : IO Unit := do
  let path :: flags := args
    | throw (IO.userError "usage: radioproof test_vectors.json [--mutate] [--smoke]")
  unless flags.all (fun f => f == "--mutate" || f == "--smoke") do
    throw (IO.userError "unknown runner option")
  let json ← IO.ofExcept (Json.parse (← IO.FS.readFile path))
  let inputs : Array Signal ← IO.ofExcept (fromJson? (← IO.ofExcept (json.getObjVal? "inputs")))
  let model := if flags.contains "--mutate" then mutate Baseline.network else Baseline.network
  let count := if flags.contains "--smoke" then min 50 inputs.size else inputs.size
  for i in [:count] do
    let x := inputs[i]!
    unless x.size == 2 && x.all (fun ch =>
        ch.size == 128 && ch.all (fun v => -128 <= v && v <= 127)) do
      throw (IO.userError s!"invalid INT8 input at index {i}")
    IO.println (asJson (forward model x) (i < 50)).compress
