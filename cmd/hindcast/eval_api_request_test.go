package main

import "testing"

func TestEvalRequestBodyOpus55UsesAutoToolChoice(t *testing.T) {
	b := evalRequestBody("claude-opus-5-5", "sys", "p")
	if tc := b["tool_choice"].(map[string]any); tc["type"] != "auto" {
		t.Fatalf("tool_choice = %v, want auto", tc)
	}
	if oc, ok := b["output_config"].(map[string]any); !ok || oc["effort"] != "low" {
		t.Fatalf("output_config = %v, want effort low", b["output_config"])
	}
	if got := b["max_tokens"]; got != 1024*13/10+4096 {
		t.Fatalf("max_tokens = %v", got)
	}
	tool := b["tools"].([]any)[0].(map[string]any)
	if tool["strict"] != true || tool["input_schema"].(map[string]any)["additionalProperties"] != false {
		t.Fatalf("tool not strict: %v", tool)
	}
}

func TestEvalRequestBodyHaiku55ForcesTool(t *testing.T) {
	b := evalRequestBody("claude-haiku-5-5", "sys", "p")
	if tc := b["tool_choice"].(map[string]any); tc["type"] != "tool" || tc["name"] != "hindcast_estimate" {
		t.Fatalf("tool_choice = %v, want forced hindcast_estimate", tc)
	}
	if _, ok := b["output_config"]; ok {
		t.Fatal("Haiku request should carry no output_config")
	}
	if got := b["max_tokens"]; got != 1024*13/10 {
		t.Fatalf("max_tokens = %v", got)
	}
}

func TestEvalRequestBodyOlderModelUnchanged(t *testing.T) {
	b := evalRequestBody("claude-sonnet-4-6", "sys", "p")
	if b["max_tokens"] != 1024 || b["tool_choice"].(map[string]any)["type"] != "tool" {
		t.Fatalf("older model request changed: %v", b)
	}
}

func TestFiveGenSkipsHaiku45(t *testing.T) {
	for model, want := range map[string]bool{
		"claude-haiku-4-5": false, "claude-haiku-4-5-20251001": false, "claude-sonnet-4-6": false,
		"claude-haiku-5-5": true, "claude-opus-5": true, "claude-fable-5-2": true,
	} {
		if got := fiveGen(model); got != want {
			t.Errorf("fiveGen(%q) = %v, want %v", model, got, want)
		}
	}
}
