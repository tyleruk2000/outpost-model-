// Real disposable Task 1 response, retained as a test fixture.
export const nativeFixture = {
  "preview_request": {
    "run_id": "af47aa9a5f12",
    "dataset_id": "8f914c5f1109",
    "step": 1,
    "format": "snapshot",
    "confirm_private": false,
    "expected_revision": "be870b1d8149b04ed37ba2adb4d427f5847621bb880b14c76cff89c07d42b268"
  },
  "preview_response": {
    "version": 1,
    "source": {
      "run_id": "af47aa9a5f12",
      "step": 1,
      "revision": "be870b1d8149b04ed37ba2adb4d427f5847621bb880b14c76cff89c07d42b268",
      "kind": "gpt",
      "format": "snapshot",
      "file_bytes": 22835,
      "architecture": {
        "vocab_size": 8,
        "n_layer": 1,
        "n_head": 2,
        "n_embd": 16,
        "block_size": 8,
        "dropout": 0.35,
        "use_position": true,
        "use_causal_mask": true,
        "use_residual": true,
        "use_layer_norm": true,
        "use_mlp": true,
        "tie_weights": true,
        "head_size": 8,
        "parameter_count": 3568,
        "parameter_bytes": 14272
      },
      "settings": {
        "seed": 0,
        "batch_size": 2,
        "steps": 2,
        "learning_rate": 0.003,
        "weight_decay": 0.1,
        "warmup_steps": 0,
        "grad_clip": 1.0,
        "sampling": "random"
      },
      "tokeniser": {
        "id": "2229912a34f4",
        "type": "char",
        "sha256": "481e7eb931fd315adef990b5b7f55d655dac6825c2ba32465686d3ddf242d590"
      },
      "capabilities": [
        "surprise",
        "components",
        "neurons",
        "timeline",
        "walkthrough"
      ]
    },
    "dataset": {
      "id": "8f914c5f1109",
      "name": "new",
      "private": false
    },
    "input_evidence": {
      "version": 1,
      "dataset_id": "8f914c5f1109",
      "dataset_fingerprint": "b8309ff01eb41167dc2fca41ee791e076e00074aa9bed5e4968ecb285f0b3ca8",
      "tokeniser_id": "2229912a34f4",
      "tokeniser_sha256": "481e7eb931fd315adef990b5b7f55d655dac6825c2ba32465686d3ddf242d590",
      "splits": {
        "train": {
          "text_sha256": "39679f9ab854bd54bfa3b80e3b410ad470906dce57b0fea35f6b89f656cb5d10",
          "ids_sha256": "7fdc7c4ec60da60cefc95b86d948d5f42274ea2a2ca5ca77fad8a6671225b792",
          "tokens": 225
        },
        "val": {
          "text_sha256": "105f3af0e977e911f454421e8d2467dbbc099d1d80b47d75240a40d67c898890",
          "ids_sha256": "346f3e2adaa5544de7a5d1328f7470d3cc7c371284ab6d68d319a14728fc1f44",
          "tokens": 25
        }
      }
    },
    "privacy": {
      "parent_private": false,
      "dataset_private": false,
      "private": false
    },
    "recipe": {
      "objective": "continued_prose_next_token",
      "optimiser": "fresh_adamw",
      "start_step": 0,
      "device": "cpu",
      "steps": {
        "min": 1,
        "max": 1000
      },
      "learning_rate": {
        "min": 1e-05,
        "max": 0.01
      },
      "seed": {
        "min": 0,
        "max": 2147483647
      },
      "batch_size": 2,
      "sampling": "random",
      "unknown_tokens": "kept_in_input_and_targets",
      "min_known_targets_per_split": 8,
      "checkpoint_interval": 25
    },
    "parent_training_overlap": "unknown",
    "available": true,
    "split_preview": {
      "train": {
        "tokens": 225,
        "unknown_tokens": 22,
        "known_target_tokens": 202,
        "first_pairs": [
          {
            "position": 0,
            "input": {
              "id": 7,
              "text": "f",
              "unknown": false
            },
            "target": {
              "id": 6,
              "text": "e",
              "unknown": false
            }
          },
          {
            "position": 1,
            "input": {
              "id": 6,
              "text": "e",
              "unknown": false
            },
            "target": {
              "id": 5,
              "text": "d",
              "unknown": false
            }
          },
          {
            "position": 2,
            "input": {
              "id": 5,
              "text": "d",
              "unknown": false
            },
            "target": {
              "id": 1,
              "text": " ",
              "unknown": false
            }
          },
          {
            "position": 3,
            "input": {
              "id": 1,
              "text": " ",
              "unknown": false
            },
            "target": {
              "id": 4,
              "text": "c",
              "unknown": false
            }
          },
          {
            "position": 4,
            "input": {
              "id": 4,
              "text": "c",
              "unknown": false
            },
            "target": {
              "id": 3,
              "text": "b",
              "unknown": false
            }
          },
          {
            "position": 5,
            "input": {
              "id": 3,
              "text": "b",
              "unknown": false
            },
            "target": {
              "id": 2,
              "text": "a",
              "unknown": false
            }
          },
          {
            "position": 6,
            "input": {
              "id": 2,
              "text": "a",
              "unknown": false
            },
            "target": {
              "id": 1,
              "text": " ",
              "unknown": false
            }
          },
          {
            "position": 7,
            "input": {
              "id": 1,
              "text": " ",
              "unknown": false
            },
            "target": {
              "id": 0,
              "text": "\ufffd",
              "unknown": true
            }
          }
        ]
      },
      "val": {
        "tokens": 25,
        "unknown_tokens": 0,
        "known_target_tokens": 24,
        "first_pairs": [
          {
            "position": 0,
            "input": {
              "id": 5,
              "text": "d",
              "unknown": false
            },
            "target": {
              "id": 6,
              "text": "e",
              "unknown": false
            }
          },
          {
            "position": 1,
            "input": {
              "id": 6,
              "text": "e",
              "unknown": false
            },
            "target": {
              "id": 7,
              "text": "f",
              "unknown": false
            }
          },
          {
            "position": 2,
            "input": {
              "id": 7,
              "text": "f",
              "unknown": false
            },
            "target": {
              "id": 1,
              "text": " ",
              "unknown": false
            }
          },
          {
            "position": 3,
            "input": {
              "id": 1,
              "text": " ",
              "unknown": false
            },
            "target": {
              "id": 2,
              "text": "a",
              "unknown": false
            }
          },
          {
            "position": 4,
            "input": {
              "id": 2,
              "text": "a",
              "unknown": false
            },
            "target": {
              "id": 3,
              "text": "b",
              "unknown": false
            }
          },
          {
            "position": 5,
            "input": {
              "id": 3,
              "text": "b",
              "unknown": false
            },
            "target": {
              "id": 4,
              "text": "c",
              "unknown": false
            }
          },
          {
            "position": 6,
            "input": {
              "id": 4,
              "text": "c",
              "unknown": false
            },
            "target": {
              "id": 1,
              "text": " ",
              "unknown": false
            }
          },
          {
            "position": 7,
            "input": {
              "id": 1,
              "text": " ",
              "unknown": false
            },
            "target": {
              "id": 5,
              "text": "d",
              "unknown": false
            }
          }
        ]
      }
    },
    "unavailable": [],
    "preparation_id": "3c5c2d6dc52b9b3284800a210353379c4380cb6510a8f754ff0ba795cb45be95"
  },
  "start_request": {
    "run_id": "af47aa9a5f12",
    "dataset_id": "8f914c5f1109",
    "step": 1,
    "format": "snapshot",
    "confirm_private": false,
    "expected_revision": "be870b1d8149b04ed37ba2adb4d427f5847621bb880b14c76cff89c07d42b268",
    "steps": 4,
    "learning_rate": 0.001,
    "seed": 73,
    "preparation_id": "3c5c2d6dc52b9b3284800a210353379c4380cb6510a8f754ff0ba795cb45be95"
  },
  "start_response": {
    "id": "3b399e0a8b7c",
    "kind": "gpt",
    "config": {
      "n_layer": 1,
      "n_head": 2,
      "n_embd": 16,
      "block_size": 8,
      "dropout": 0.35,
      "use_position": true,
      "use_causal_mask": true,
      "use_residual": true,
      "use_layer_norm": true,
      "use_mlp": true,
      "tie_weights": true,
      "dataset_id": "8f914c5f1109",
      "tokeniser_id": "2229912a34f4",
      "device": "cpu",
      "save_initial": true,
      "batch_size": 2,
      "warmup_steps": 0,
      "weight_decay": 0.1,
      "grad_clip": 1.0,
      "sampling": "random",
      "eval_interval": 25,
      "checkpoint_interval": 25,
      "snapshot_interval": 0,
      "sample_prompt": "\n",
      "steps": 4,
      "learning_rate": 0.001,
      "seed": 73,
      "native_fine_tuning": {
        "version": 1,
        "starting_weights_sha256": "2988d5ad7a38634e6767571fa8dc588773bf8417bd9b0d1cae79d319971374c2",
        "starting_weights_bytes": 14272,
        "source": {
          "run_id": "af47aa9a5f12",
          "step": 1,
          "revision": "be870b1d8149b04ed37ba2adb4d427f5847621bb880b14c76cff89c07d42b268",
          "kind": "gpt",
          "format": "snapshot",
          "file_bytes": 22835,
          "architecture": {
            "vocab_size": 8,
            "n_layer": 1,
            "n_head": 2,
            "n_embd": 16,
            "block_size": 8,
            "dropout": 0.35,
            "use_position": true,
            "use_causal_mask": true,
            "use_residual": true,
            "use_layer_norm": true,
            "use_mlp": true,
            "tie_weights": true,
            "head_size": 8,
            "parameter_count": 3568,
            "parameter_bytes": 14272
          },
          "settings": {
            "seed": 0,
            "batch_size": 2,
            "steps": 2,
            "learning_rate": 0.003,
            "weight_decay": 0.1,
            "warmup_steps": 0,
            "grad_clip": 1.0,
            "sampling": "random"
          },
          "tokeniser": {
            "id": "2229912a34f4",
            "type": "char",
            "sha256": "481e7eb931fd315adef990b5b7f55d655dac6825c2ba32465686d3ddf242d590"
          },
          "capabilities": [
            "surprise",
            "components",
            "neurons",
            "timeline",
            "walkthrough"
          ]
        },
        "dataset": {
          "id": "8f914c5f1109",
          "name": "new",
          "private": false
        },
        "privacy": {
          "parent_private": false,
          "dataset_private": false,
          "private": false
        },
        "recipe": {
          "objective": "continued_prose_next_token",
          "optimiser": "fresh_adamw",
          "start_step": 0,
          "device": "cpu",
          "steps": {
            "min": 1,
            "max": 1000
          },
          "learning_rate": {
            "min": 1e-05,
            "max": 0.01
          },
          "seed": {
            "min": 0,
            "max": 2147483647
          },
          "batch_size": 2,
          "sampling": "random",
          "unknown_tokens": "kept_in_input_and_targets",
          "min_known_targets_per_split": 8,
          "checkpoint_interval": 25
        },
        "preparation_id": "3c5c2d6dc52b9b3284800a210353379c4380cb6510a8f754ff0ba795cb45be95",
        "parent_training_overlap": "unknown"
      },
      "trained_on": {
        "dataset_id": "8f914c5f1109",
        "dataset_name": "new",
        "dataset_private": false,
        "format_version": 2,
        "dataset_fingerprint": "b8309ff01eb41167dc2fca41ee791e076e00074aa9bed5e4968ecb285f0b3ca8",
        "text_sha256": {
          "train": "39679f9ab854bd54bfa3b80e3b410ad470906dce57b0fea35f6b89f656cb5d10",
          "validation": "105f3af0e977e911f454421e8d2467dbbc099d1d80b47d75240a40d67c898890"
        },
        "cleaning": [],
        "tokeniser_id": "2229912a34f4",
        "tokeniser_sha256": "481e7eb931fd315adef990b5b7f55d655dac6825c2ba32465686d3ddf242d590",
        "sampling": "random",
        "sampling_plan": {
          "mode": "random",
          "train_tokens": 225,
          "tokens_per_step": 16,
          "tokens_per_epoch": 225,
          "steps_per_epoch": 14,
          "epochs": 0.28444444444444444,
          "summary": "About 0.28 times the training text, with repeats."
        },
        "recorded_at": "2026-12-03T09:31:48+00:00"
      },
      "input_evidence": {
        "version": 1,
        "dataset_id": "8f914c5f1109",
        "dataset_fingerprint": "b8309ff01eb41167dc2fca41ee791e076e00074aa9bed5e4968ecb285f0b3ca8",
        "tokeniser_id": "2229912a34f4",
        "tokeniser_sha256": "481e7eb931fd315adef990b5b7f55d655dac6825c2ba32465686d3ddf242d590",
        "splits": {
          "train": {
            "text_sha256": "39679f9ab854bd54bfa3b80e3b410ad470906dce57b0fea35f6b89f656cb5d10",
            "ids_sha256": "7fdc7c4ec60da60cefc95b86d948d5f42274ea2a2ca5ca77fad8a6671225b792",
            "tokens": 225
          },
          "val": {
            "text_sha256": "105f3af0e977e911f454421e8d2467dbbc099d1d80b47d75240a40d67c898890",
            "ids_sha256": "346f3e2adaa5544de7a5d1328f7470d3cc7c371284ab6d68d319a14728fc1f44",
            "tokens": 25
          }
        }
      }
    },
    "status": "running",
    "step": 0,
    "total_steps": 4,
    "error": null,
    "created_at": "2026-12-03T09:31:48.307217+00:00",
    "checkpoints": [],
    "last_train_loss": null,
    "last_val_loss": null,
    "snapshots": [],
    "steps_available": [],
    "disk_bytes": null,
    "experiment": null,
    "queue_position": null,
    "hardware_summary": null,
    "warning": null,
    "archived": false,
    "checkpoint_operation_pending": false,
    "checkpoint_location_connected": null,
    "token_location_connected": null,
    "archive_bytes": 0,
    "archive_connected": null
  }
} as const;
