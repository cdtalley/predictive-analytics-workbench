import { Workbench } from "@/components/Workbench";
import type { IndexArtifact, VerticalArtifact, VerticalId } from "@/lib/types";
import { readFileSync } from "fs";
import path from "path";

function loadJson<T>(rel: string): T {
  const full = path.join(process.cwd(), "public", "data", rel);
  return JSON.parse(readFileSync(full, "utf8")) as T;
}

export default function HomePage() {
  const index = loadJson<IndexArtifact>("index.json");
  const verticals: VerticalId[] = ["supply_chain", "churn", "healthcare"];
  const artifacts = Object.fromEntries(
    verticals.map((v) => [v, loadJson<VerticalArtifact>(`${v}.json`)]),
  ) as Record<VerticalId, VerticalArtifact>;

  return <Workbench index={index} artifacts={artifacts} />;
}
