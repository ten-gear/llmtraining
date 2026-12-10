import { join } from "node:path";
import { checkpointDirectory } from "../src/checkpoint.js";
import { logDirectory } from "../src/metrics.js";
import { trainGpt2 } from "../src/gpt2_train.js";
import { prepareTinyStories } from "./prepare_tinystories.js";
import { tokenPath } from "../src/tinystories_data.js";

function isDirectRun(script: string): boolean {
    const entry = process.argv[1]?.replaceAll("\\", "/");
    return entry !== undefined && (entry.endsWith(`/${script}.ts`) || entry.endsWith(`/${script}.js`));
}

if (isDirectRun("train_tinystories")) {
    await trainGpt2({
        name: "TinyStories",
        checkpoints: join(checkpointDirectory, "tinystories"),
        logs: join(logDirectory, "tinystories"),
        prepare: prepareTinyStories,
        tokenPath,
    });
}
