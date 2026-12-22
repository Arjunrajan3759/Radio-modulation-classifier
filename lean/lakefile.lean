import Lake
open Lake DSL

package RadioProof where

@[default_target]
lean_lib RadioProof where

@[default_target]
lean_exe radioproof where
  root := `Main
