/- Network forward pass over mathematical integers. -/
import RadioProof.Defs
import RadioProof.Check

namespace RadioProof

abbrev Signal := Array (Array Int)
abbrev Rows := Array (Array Int × Int)

/-- Convert the named lists to indexed rows once, before running any inputs. -/
def toRows (ns : List Neuron) : Rows :=
  ns.toArray.map fun n => (n.1.toArray, n.2)

structure Conv where
  rows : Rows
  kernel : Nat
  pad : Nat
  scale : Requant

structure Network where
  conv1 : Conv
  conv2 : Conv
  conv3 : Conv
  hidden : Rows
  scale : Requant
  output : Rows

def convBlock (layer : Conv) (x : Signal) : Signal :=
  let width := x[0]!.size
  -- Share each window across filters. Channel precedes kernel position.
  let windows := (Array.range width).map fun t => Id.run do
    let mut window := Array.emptyWithCapacity (x.size * layer.kernel)
    for channel in x do
      for k in [:layer.kernel] do
        let p := t + k
        let value := if p < layer.pad || p >= width + layer.pad then 0
                     else channel[p - layer.pad]!
        window := window.push value
    return window
  layer.rows.map fun row =>
    maxPool (windows.map fun window => requant (dot row.1 window row.2) layer.scale)

def dense (rows : Rows) (x : Array Int) : Array Int :=
  rows.map fun row => dot row.1 x row.2

structure Trace where
  conv1 : Signal
  conv2 : Signal
  conv3 : Signal
  dense1 : Array Int
  dense2 : Array Int

def forward (model : Network) (x : Signal) : Trace :=
  let c1 := convBlock model.conv1 x
  let c2 := convBlock model.conv2 c1
  let c3 := convBlock model.conv3 c2
  let h := (dense model.hidden c3.flatten).map fun acc => requant acc model.scale
  ⟨c1, c2, c3, h, dense model.output h⟩

end RadioProof
