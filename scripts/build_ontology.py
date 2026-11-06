"""Build the serialized Sulston ontology."""

from __future__ import annotations

import pandas as pd

from lgi.ontology import Ontology, read_table_s6
from lgi.paths import DERIVED_DIR, RAW_DIR
from lgi.provenance import start_run

if __name__ == "__main__":
    run = start_run("build_ontology", {})
    input_path = RAW_DIR / "packer2019/tables_s1_s6_s9_s12_s13_s15_s16.xlsx"
    table = read_table_s6(input_path)
    ontology = Ontology.from_table_s6(table)
    output_path = DERIVED_DIR / "ontology/sulston_cells.tsv"
    rows = []
    for name in sorted(ontology.cells):
        cell = ontology.get(name)
        rows.append(
            {
                "name": cell.name,
                "parent": cell.parent,
                "birth_time": cell.birth_time,
                "division_time": cell.division_time,
                "clade": cell.clade,
                "generation_within_clade": cell.generation_within_clade,
                "annotation_name": cell.annotation_name,
                "dies": "true" if cell.dies else "false",
                "n_children": len(ontology.children(name)),
            }
        )
    frame = pd.DataFrame(rows)
    frame["generation_within_clade"] = frame["generation_within_clade"].astype("Int64")
    frame["n_children"] = frame["n_children"].astype("Int64")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(
        output_path,
        sep="\t",
        index=False,
        na_rep="",
        lineterminator="\n",
        float_format="%.10g",
    )
    run.add_input(input_path)
    run.add_output(output_path)
    run.finish()
