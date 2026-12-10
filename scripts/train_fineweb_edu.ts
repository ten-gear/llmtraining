import { join } from "node:path";
import { checkpointDirectory } from "../src/checkpoint.js";
import { logDirectory } from "../src/metrics.js";
import { trainGpt2 } from "../src/gpt2_train.js";
import { prepareFinewebEdu } from "./prepare_fineweb_edu.js";
import { tokenPath } from "../src/fineweb_edu_data.js";

function isDirectRun(script: string): boolean {
    const entry = process.argv[1]?.replaceAll("\\", "/");
    return entry !== undefined && (entry.endsWith(`/${script}.ts`) || entry.endsWith(`/${script}.js`));
}

if (isDirectRun("train_fineweb_edu")) {
    await trainGpt2({
        name: "FineWeb-Edu",
        checkpoints: join(checkpointDirectory, "fineweb-edu"),
        logs: join(logDirectory, "fineweb-edu"),
        prepare: prepareFinewebEdu,
        tokenPath,
    });
}
