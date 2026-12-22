import Lake
open Lake DSL

package RadioProof where

lean_lib RadioProof where

@[default_target]
lean_exe radioproof where
  root := `Main
