// This list is the only source-view catalogue. Each file is included because a reader guide
// links it. Vite creates local chunks and a route can only open these exact keys.
const SOURCE_LOADERS = import.meta.glob<string>([
  "../../../../LICENSE",
  "../../../../examples/coding-laboratory/tiny_model.py",
  "../../../../examples/reproduce_by_hand/{saved_gpt,microscope,follow_one_example,recorder_exchange}.py",
  "../../../../examples/context/{falcon_practice,request_trace}.py",
  "../../../../scripts/{coding-lab,prepare-coding-lab}.sh",
  "../../../../compose.yaml",
  "../../../../docs/experiments-results.json",
  "../../../../docs/superpowers/handoff/2026-11-29-deeper-look/task-27-report.md",
  "../../../../docs/superpowers/handoff/2026-12-01-knowledge-base/task-4-provider-report.md",
  "../../../../docs/superpowers/handoff/2026-12-01-knowledge-base/RESUME.md",
  "../../../../docs/superpowers/specs/2026-11-28-model-lab-design.md",
  "../../../../server/modellab/fleet/{protocol,peer_auth,send,run_limits,compare}.py",
  "../../../../server/modellab/mcp_server/{protocol,records}.py",
  "../../../../server/modellab/agents/code_mode/{interpreter,pattern}.py",
  "../../../../server/modellab/agents/gateway/{request,bucket,core}.py",
  "../../../../server/modellab/agents/safety/{practice_tools,defences,judge}.py",
  "../../../../server/modellab/distil/{topics,teacher,train}.py",
  "../../../../server/modellab/evaluation/{stats,scorers,looks}.py",
  "../../../../server/modellab/interventions/{hooks,metric,pairs,copying}.py",
  "../../../../examples/data_tools/spark/process.py",
  "../../../../examples/data_tools/delta/lesson.py",
  "../../../../examples/data_tools/mlflow/{record.py,serve.py}",
  "../../../../examples/data_tools/airflow/{pipeline.py,dags/modellab_pipeline.py,tests/test_pipeline.py}",
  "../../../../examples/{attention_numpy,ngram_baseline,lab_lifecycle,lab_chat,knowledge_base,train_bpe,train_tiny,sample,read_attention,score_text,logit_lens,one_training_step}.py",
  "../../../../examples/knowledge_base_notes/{falcon-3,falcon-5,retrieval-falcon,retrieval-rack,retrieval-cable,retrieval-owl}.txt",
  "../../../../examples/standard_tools/{pyproject.toml,train.py,adapt.py,inspect_saved.py}",
  "../../../../examples/embeddings/{prepare.py,scratch.py,embedding_numpy.py,evaluate.py,stage_development.py}",
  "../../../../exercises/{01_char_tokeniser,02_bpe_merge_step,03_embeddings,04_one_attention_head,05_causal_mask,06_multi_head_attention,07_mlp,08_block,09_full_model,10_loss,11_training_step,12_sampling}/exercise.py",
  "../../../../exercises/{solutions,train_model}.py",
  "../../../../scripts/{start.sh,record_edge_evidence.py}",
  "../../../../runtime/gpt2_product/policy.json",
  "../../../../server/modellab/recorder/{capture,model_assets,protocol,proxy,routes,service}.py",
  "../../../../server/tests/test_recorder_proxy.py",
  "../../../../server/modellab/chat/{routes,measurements}.py",
  "../../../../server/modellab/edge/{variants,bench,worker}.py",
  "../../../../examples/embeddings/minilm/{assets.py,export-toolchain/wheels-macos-arm64-cp313.json}",
  "../../../../server/modellab/knowledge/{dense,lexical,projection,prompts,routes,source,retrieval,native,service,ollama,workflow}.py",
  "../../../../server/modellab/datasets/{build_report,builds,store}.py",
  "../../../../server/modellab/datasets/{extract,formats,one_format,notes_snapshots}.py",
  "../../../../server/modellab/thinking/{runs,template,steps,steps_runs}.py",
  "../../../../server/modellab/learn_lookup/{arms,lesson,runs,qwen}.py",
  "../../../../examples/standard_tools/chat_notes/notes.py",
  "../../../../server/modellab/agents/{runner,tools,tasks,team,service,ollama_tools,workflows,durable,browser,browser_runs,actor_turn}.py",
  "../../../../server/modellab/classic/{table,logistic,tree,boosting,scoring,kmeans,linear}.py",
  "../../../../examples/classic_models/{compare.py,test_agreement.py,pyproject.toml}",
  "../../../../server/modellab/outpost_chat/{tokeniser,template,context,replay,outpost_eval}.py",
  "../../../../server/modellab/child_exchange.py",
  "../../../../server/modellab/hardware.py",
  "../../../../server/modellab/locations.py",
  "../../../../server/modellab/storage.py",
  "../../../../server/modellab/inspect/{attribution,checkpoint_tensors,model_debugger_capture,model_debugger_jobs,model_debugger_process,model_debugger_routes,model_target_routes,model_targets,model_tensor_routes,neuron_lesson,neurons,service,surprise,trace,training_lesson}.py",
  "../../../../server/modellab/inspect/{model_projections_math,model_projections_routes,model_token_frequency_counts,model_token_frequency_routes}.py",
  "../../../../server/modellab/inspect/{checkpoint,checkpoint_frames,model_prompt_forward,model_prompt_provider,model_prompt_routes}.py",
  "../../../../server/modellab/kinds/{base,gpt_kind,registry}.py",
  "../../../../server/modellab/model/{edits,gpt,sampling}.py",
  "../../../../server/modellab/model/{lora,quantise}.py",
  "../../../../server/modellab/model_tree/{build,files}.py",
  "../../../../server/modellab/inference/{batched,sampling_lab,json_grammar,constrained}.py",
  "../../../../server/modellab/openai/routes.py",
  "../../../../server/modellab/tokenisers/{base,bpe,char,checked,compare,prompt,word}.py",
  "../../../../server/modellab/training/{lesson,loop,one_step,schedule,timing,weight_updates}.py",
  "../../../../server/tests/{test_examples,test_kinds,test_knowledge_example,test_changed_note_experiment}.py",
], { query: "?raw", import: "default" });

// Client files resolve relative to this folder after Vite normalises their paths.
const CLIENT_SOURCE_LOADERS = import.meta.glob<string>(["../chat/portableReply.ts", "../edge/edgeSources.json", "../edge/edgeEvidence.json"], { query: "?raw", import: "default" });

const IMAGE_URLS = import.meta.glob<string>("../../../../docs/screenshots/*.{png,jpg,jpeg,webp,gif}", {
  eager: true, query: "?url", import: "default",
});

const REPOSITORY = "../../../../";

export function findSource(path: string): (() => Promise<string>) | undefined {
  return SOURCE_LOADERS[REPOSITORY + path] ?? (path.startsWith("web/src/features/")
    ? CLIENT_SOURCE_LOADERS["../" + path.slice("web/src/features/".length)] : undefined);
}

export function findImage(path: string): string | undefined {
  return IMAGE_URLS[REPOSITORY + path];
}
