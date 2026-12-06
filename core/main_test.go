package main

import (
	"bytes"
	"context"
	"encoding/json"
	"image"
	"image/color"
	"image/jpeg"
	"io"
	"net/http"
	"net/http/httptest"
	"sync/atomic"
	"testing"
	"time"
)

func testJPEG() []byte {
	img := image.NewRGBA(image.Rect(0, 0, 384, 384))
	for y := 0; y < 384; y++ {
		for x := 0; x < 384; x++ {
			img.SetRGBA(x, y, color.RGBA{R: 90, G: 100, B: 150, A: 255})
		}
	}
	var out bytes.Buffer
	_ = jpeg.Encode(&out, img, &jpeg.Options{Quality: 88})
	return out.Bytes()
}

func TestScorerRequiresPreparedFaceCrop(t *testing.T) {
	var calls atomic.Int32
	model := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) { calls.Add(1) }))
	defer model.Close()
	server := httptest.NewServer(handler("test-key", model.URL, "", model.Client()))
	defer server.Close()
	for _, photo := range [][]byte{[]byte("not an image"), testJPEG()[:100]} {
		response, err := http.Post(server.URL+"/score", "image/jpeg", bytes.NewReader(photo))
		if err != nil {
			t.Fatal(err)
		}
		_ = response.Body.Close()
		if response.StatusCode != 400 {
			t.Fatalf("status=%d, want 400", response.StatusCode)
		}
	}
	if calls.Load() != 0 {
		t.Fatalf("model calls=%d, want 0", calls.Load())
	}
}

func TestScorerSendsOnlyCrop(t *testing.T) {
	var calls atomic.Int32
	model := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls.Add(1)
		body, err := io.ReadAll(r.Body)
		if err != nil {
			t.Error(err)
		}
		scoreAt := bytes.Index(body, []byte(`"score":{`))
		commentAt := bytes.Index(body, []byte(`"comment":{`))
		if scoreAt < 0 || commentAt < 0 || scoreAt > commentAt {
			t.Errorf("score must precede comment in JSON schema")
		}
		var payload map[string]any
		if err := json.Unmarshal(body, &payload); err != nil {
			t.Error(err)
		}
		if payload["model"] != modelNameForTest() {
			t.Errorf("wrong model: %v", payload["model"])
		}
		_ = json.NewEncoder(w).Encode(map[string]any{"choices": []any{map[string]any{"message": map[string]string{
			"content": `{"score":100,"comment":"밝은 인상입니다."}`,
		}}}})
	}))
	defer model.Close()
	server := httptest.NewServer(handler("test-key", model.URL, "", model.Client()))
	defer server.Close()
	response, err := http.Post(server.URL+"/score", "image/jpeg", bytes.NewReader(testJPEG()))
	if err != nil {
		t.Fatal(err)
	}
	defer response.Body.Close()
	var got scoreResult
	if err := json.NewDecoder(response.Body).Decode(&got); err != nil {
		t.Fatal(err)
	}
	if response.StatusCode != 200 || got.Score != 100 || calls.Load() != 1 {
		t.Fatalf("status=%d score=%d calls=%d", response.StatusCode, got.Score, calls.Load())
	}
}

func modelNameForTest() string { return model }

func TestScoreRetriesStalledResponseBody(t *testing.T) {
	var calls atomic.Int32
	modelServer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if calls.Add(1) == 1 {
			w.WriteHeader(http.StatusOK)
			w.(http.Flusher).Flush()
			<-r.Context().Done()
			return
		}
		_, _ = w.Write([]byte(`{"choices":[{"message":{"content":"{\"score\":91,\"comment\":\"환한 미소가 좋아요.\"}"}}]}`))
	}))
	defer modelServer.Close()
	result, err := scoreWithRetry(context.Background(), modelServer.Client(), "test-key", modelServer.URL,
		testJPEG(), "stalled-body", 50*time.Millisecond)
	if err != nil || result.Score != 91 || calls.Load() != 2 {
		t.Fatalf("result=%+v error=%v calls=%d", result, err, calls.Load())
	}
}

func TestScoreDoesNotRetryPermanentError(t *testing.T) {
	var calls atomic.Int32
	modelServer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		calls.Add(1)
		w.WriteHeader(http.StatusTooManyRequests)
	}))
	defer modelServer.Close()
	_, err := scoreWithRetry(context.Background(), modelServer.Client(), "test-key", modelServer.URL,
		testJPEG(), "rate-limit", 50*time.Millisecond)
	if err == nil || calls.Load() != 1 {
		t.Fatalf("error=%v calls=%d", err, calls.Load())
	}
}

func TestCaptionKeepsScoreAndFallsBack(t *testing.T) {
	var failCaption atomic.Bool
	modelServer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var payload struct {
			Model string `json:"model"`
		}
		if err := json.NewDecoder(r.Body).Decode(&payload); err != nil {
			t.Error(err)
		}
		if payload.Model == model {
			_, _ = w.Write([]byte(`{"choices":[{"message":{"content":"{\"score\":100,\"comment\":\"기존 코멘트입니다.\"}"}}]}`))
			return
		}
		if failCaption.Load() {
			w.WriteHeader(http.StatusBadGateway)
			return
		}
		_, _ = w.Write([]byte(`{"choices":[{"message":{"content":"{\"comments\":[\"미소가 환하게 빛나요!\",\"눈빛이 정말 선명해요!\",\"편안한 표정이 좋아요!\"]}"}}]}`))
	}))
	defer modelServer.Close()
	server := httptest.NewServer(handler("test-key", modelServer.URL, "openai/gpt-5.4-mini", modelServer.Client()))
	defer server.Close()
	post := func() scoreResult {
		response, err := http.Post(server.URL+"/score", "image/jpeg", bytes.NewReader(testJPEG()))
		if err != nil {
			t.Fatal(err)
		}
		defer response.Body.Close()
		if response.StatusCode != 200 {
			t.Fatalf("status=%d", response.StatusCode)
		}
		var result scoreResult
		if err := json.NewDecoder(response.Body).Decode(&result); err != nil {
			t.Fatal(err)
		}
		return result
	}
	first := post()
	if first.Score != 100 || first.Comment != "미소가 환하게 빛나요!" {
		t.Fatalf("caption result=%+v", first)
	}
	failCaption.Store(true)
	second := post()
	if second.Score != 100 || second.Comment != "기존 코멘트입니다." {
		t.Fatalf("fallback result=%+v", second)
	}
}

func TestCaptionHistoryAvoidsRecentWording(t *testing.T) {
	history := &captionHistory{}
	first := "눈빛이 단번에 장면을 장악해요."
	history.choose(nil, first)
	chosen := history.choose([]string{first, "미소가 환하게 빛나요!"}, "fallback")
	if chosen != "미소가 환하게 빛나요!" {
		t.Fatalf("chosen=%q", chosen)
	}
	polite := (&captionHistory{}).choose([]string{"이건 반말이야!", "표정이 참 편안해요."}, "fallback")
	if polite != "표정이 참 편안해요." {
		t.Fatalf("polite caption=%q", polite)
	}
}
