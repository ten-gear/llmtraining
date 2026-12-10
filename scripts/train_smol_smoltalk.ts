import { join } from "node:path";
import { checkpointDirectory } from "../src/checkpoint.js";
import { logDirectory } from "../src/metrics.js";
import { trainGpt2 } from "../src/gpt2_train.js";
import { prepareSmolSmoltalk } from "./prepare_smol_smoltalk.js";
import { tokenPath } from "../src/smol_smoltalk_data.js";

function isDirectRun(script: string): boolean {
    const entry = process.argv[1]?.replaceAll("\\", "/");
    return entry !== undefined && (entry.endsWith(`/${script}.ts`) || entry.endsWith(`/${script}.js`));
}

if (isDirectRun("train_smol_smoltalk")) {
    await trainGpt2({
        name: "Smol-SmolTalk",
        checkpoints: join(checkpointDirectory, "smol-smoltalk"),
        logs: join(logDirectory, "smol-smoltalk"),
        prepare: prepareSmolSmoltalk,
        tokenPath,
        supervised: true,
        initCheckpoints: join(checkpointDirectory, "fineweb-edu"),
    });
}
