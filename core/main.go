package main

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"image/jpeg"
	"io"
	"log"
	"net"
	"net/http"
	"os"
	"strings"
	"sync"
	"time"
	"unicode"
	"unicode/utf8"
)

const model = "qwen/qwen4-35b-a3b"
const prompt = "사진 속 한 사람의 얼굴 전체가 주는 아름다움과 인상을 한국의 대중적인 미적 취향으로 보고 0~100점의 정수로 평가하세요. 평범한 얼굴은 대체로 70~80점, 눈에 띄게 아름다운 얼굴은 85~100점에서 고르세요. 가까운 점수라도 얼굴마다 느껴지는 차이를 1점 단위로 표현하세요. 100점은 완벽한 사람이라는 뜻이 아니라 이 앱의 최고 감탄 점수로 사용할 수 있습니다. 얼굴만 평가하고 한국어로 짧은 코멘트 한 문장을 쓰세요."
const captionPrompt = "당신은 얼굴 점수 앱의 사진별 결과 한마디를 씁니다. 점수는 이미 결정됐으니 평가하지 마세요. 사진 속 얼굴에 실제로 보이는 표정과 전체적인 매력을 보고, 친구가 사진을 보자마자 건네는 자연스러운 한국어 해요체 한 문장 세 개를 제안하세요. 심사평보다 즉석의 반응에 가까운 말투를 쓰세요. 각각 공백 포함 17~27자. 세 개는 단어만 바꾸지 말고 서로 다른 관찰 포인트와 말하기 방식을 가져야 합니다. 100점이면 최고 점수다운 감탄을, 90점대는 강한 칭찬을, 80점대는 자연스러운 칭찬을 담으세요. 다른 얼굴 사진에도 그대로 붙일 수 있는 막연한 칭찬과 “조화로운 이목구비”, “매력적인 얼굴”, “시선을 사로잡는 인상”, “완벽한 비주얼”, “존재감”, “고급져”, “돋보입니다”, “치명적”, “숨이 멎다” 같은 상투어나 과장을 피하세요. 의상·배경·촬영 품질·신원·나이는 빼세요."

var debugLog = os.Getenv("DEBUG_LOG") == "1"

func debugf(format string, args ...any) {
	if debugLog {
		log.Printf("debug "+format, args...)
	}
}

type scoreResult struct {
	Score   int    `json:"score"`
	Comment string `json:"comment"`
}

type captionHistory struct {
	mu     sync.Mutex
	recent []string
}

type openRouterResponse struct {
	Choices []struct {
		Message struct {
			Content string `json:"content"`
		} `json:"message"`
	} `json:"choices"`
	Usage struct {
		PromptTokens     int     `json:"prompt_tokens"`
		CompletionTokens int     `json:"completion_tokens"`
		Cost             float64 `json:"cost"`
	} `json:"usage"`
}

type upstreamStatusError int

func (e upstreamStatusError) Error() string { return fmt.Sprintf("OpenRouter status %d", int(e)) }

func transientScoreError(err error) bool {
	var status upstreamStatusError
	if errors.As(err, &status) {
		return status == http.StatusBadGateway || status == http.StatusServiceUnavailable || status == http.StatusGatewayTimeout
	}
	var networkError net.Error
	return errors.Is(err, context.DeadlineExceeded) || errors.Is(err, io.ErrUnexpectedEOF) ||
		(errors.As(err, &networkError) && networkError.Timeout())
}

func scoreWithRetry(ctx context.Context, client *http.Client, key, modelURL string, image []byte, requestID string, attemptTimeout time.Duration) (scoreResult, error) {
	for attempt := 0; attempt < 2; attempt++ {
		attemptCtx, cancel := context.WithTimeout(ctx, attemptTimeout)
		result, err := score(attemptCtx, client, key, modelURL, image, requestID)
		cancel()
		if err == nil || attempt == 1 || ctx.Err() != nil || !transientScoreError(err) {
			return result, err
		}
		debugf("req=%s stage=score_retry error_type=%T", requestID, err)
	}
	return scoreResult{}, errors.New("score retries exhausted")
}

func score(ctx context.Context, client *http.Client, key, modelURL string, image []byte, requestID string) (scoreResult, error) {
	// JSON Schema property order influences the model's generation order.
	// Ask for the score before the prose so comments do not anchor the number.
	properties := struct {
		Score   map[string]any `json:"score"`
		Comment map[string]any `json:"comment"`
	}{
		Score:   map[string]any{"type": "integer", "minimum": 0, "maximum": 100},
		Comment: map[string]any{"type": "string"},
	}
	schema := map[string]any{
		"type":                 "object",
		"properties":           properties,
		"required":             []string{"score", "comment"},
		"additionalProperties": false,
	}
	payload := map[string]any{
		"model": model, "temperature": 0, "max_tokens": 500,
		"provider":        map[string]any{"require_parameters": true},
		"response_format": map[string]any{"type": "json_schema", "json_schema": map[string]any{"name": "face_score", "strict": true, "schema": schema}},
		"messages": []any{
			map[string]any{"role": "system", "content": prompt},
			map[string]any{"role": "user", "content": []any{
				map[string]any{"type": "text", "text": "이 얼굴 사진을 평가하세요."},
				map[string]any{"type": "image_url", "image_url": map[string]string{"url": "data:image/jpeg;base64," + base64.StdEncoding.EncodeToString(image)}},
			}},
		},
	}
	body, err := json.Marshal(payload)
	if err != nil {
		return scoreResult{}, err
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, modelURL, bytes.NewReader(body))
	if err != nil {
		return scoreResult{}, err
	}
	req.Header.Set("Authorization", "Bearer "+key)
	req.Header.Set("Content-Type", "application/json")
	start := time.Now()
	debugf("req=%s stage=openrouter_start model=%s crop_bytes=%d", requestID, model, len(image))
	resp, err := client.Do(req)
	if err != nil {
		debugf("req=%s stage=openrouter_error elapsed_ms=%d error_type=%T", requestID, time.Since(start).Milliseconds(), err)
		return scoreResult{}, err
	}
	defer resp.Body.Close()
	debugf("req=%s stage=openrouter_response status=%d elapsed_ms=%d", requestID, resp.StatusCode, time.Since(start).Milliseconds())
	if resp.StatusCode != http.StatusOK {
		return scoreResult{}, upstreamStatusError(resp.StatusCode)
	}
	var raw openRouterResponse
	if err := json.NewDecoder(io.LimitReader(resp.Body, 128<<10)).Decode(&raw); err != nil {
		debugf("req=%s stage=response_decode_error error_type=%T", requestID, err)
		return scoreResult{}, err
	}
	if len(raw.Choices) == 0 {
		debugf("req=%s stage=missing_choice", requestID)
		return scoreResult{}, errors.New("OpenRouter returned no choices")
	}
	var scored scoreResult
	if err := json.Unmarshal([]byte(raw.Choices[0].Message.Content), &scored); err != nil {
		debugf("req=%s stage=model_json_error error_type=%T", requestID, err)
		return scoreResult{}, err
	}
	if scored.Score < 0 || scored.Score > 100 || scored.Comment == "" {
		debugf("req=%s stage=model_result_invalid score=%d comment_empty=%t", requestID, scored.Score, scored.Comment == "")
		return scoreResult{}, errors.New("invalid model result")
	}
	log.Printf("model usage: req=%s model=%s input=%d output=%d cost_usd=%.8f elapsed_ms=%d", requestID, model, raw.Usage.PromptTokens, raw.Usage.CompletionTokens, raw.Usage.Cost, time.Since(start).Milliseconds())
	debugf("req=%s stage=score_final score=%d", requestID, scored.Score)
	return scored, nil
}

func captionOptions(ctx context.Context, client *http.Client, key, modelURL, captionModel string, image []byte, score int, requestID string) ([]string, error) {
	schema := map[string]any{
		"type": "object", "additionalProperties": false,
		"properties": map[string]any{"comments": map[string]any{
			"type": "array", "minItems": 3, "maxItems": 3,
			"items": map[string]any{"type": "string", "maxLength": 30},
		}},
		"required": []string{"comments"},
	}
	payload := map[string]any{
		"model": captionModel, "max_tokens": 320,
		"response_format": map[string]any{"type": "json_schema", "json_schema": map[string]any{"name": "face_captions", "strict": true, "schema": schema}},
		"messages": []any{
			map[string]any{"role": "system", "content": captionPrompt},
			map[string]any{"role": "user", "content": []any{
				map[string]any{"type": "text", "text": fmt.Sprintf("이 얼굴은 %d점입니다. 서로 다른 결과 문구 세 개를 제안하세요.", score)},
				map[string]any{"type": "image_url", "image_url": map[string]string{"url": "data:image/jpeg;base64," + base64.StdEncoding.EncodeToString(image)}},
			}},
		},
	}
	body, err := json.Marshal(payload)
	if err != nil {
		return nil, err
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, modelURL, bytes.NewReader(body))
	if err != nil {
		return nil, err
	}
	req.Header.Set("Authorization", "Bearer "+key)
	req.Header.Set("Content-Type", "application/json")
	start := time.Now()
	resp, err := client.Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("caption model status %d", resp.StatusCode)
	}
	var raw openRouterResponse
	if err := json.NewDecoder(io.LimitReader(resp.Body, 128<<10)).Decode(&raw); err != nil {
		return nil, err
	}
	if len(raw.Choices) == 0 {
		return nil, errors.New("caption model returned no choices")
	}
	var result struct {
		Comments []string `json:"comments"`
	}
	if err := json.Unmarshal([]byte(raw.Choices[0].Message.Content), &result); err != nil {
		return nil, err
	}
	if len(result.Comments) != 3 {
		return nil, errors.New("caption model returned wrong option count")
	}
	log.Printf("model usage: req=%s model=%s input=%d output=%d cost_usd=%.8f elapsed_ms=%d", requestID, captionModel, raw.Usage.PromptTokens, raw.Usage.CompletionTokens, raw.Usage.Cost, time.Since(start).Milliseconds())
	return result.Comments, nil
}

func captionGrams(s string) map[string]bool {
	letters := make([]rune, 0, len(s))
	for _, char := range strings.ToLower(s) {
		if unicode.IsLetter(char) || unicode.IsDigit(char) {
			letters = append(letters, char)
		}
	}
	grams := make(map[string]bool)
	for i := 0; i+3 <= len(letters); i++ {
		grams[string(letters[i:i+3])] = true
	}
	return grams
}

func captionSimilarity(a, b string) float64 {
	first, second := captionGrams(a), captionGrams(b)
	if len(first) == 0 || len(second) == 0 {
		return 0
	}
	shared := 0
	for gram := range first {
		if second[gram] {
			shared++
		}
	}
	return float64(shared) / float64(len(first)+len(second)-shared)
}

func (history *captionHistory) remember(comment string) {
	history.recent = append(history.recent, comment)
	if len(history.recent) > 64 {
		history.recent = history.recent[len(history.recent)-64:]
	}
}

func (history *captionHistory) choose(options []string, fallback string) string {
	history.mu.Lock()
	defer history.mu.Unlock()
	best, bestPenalty := "", 1e9
	recent := history.recent
	for _, option := range options {
		option = strings.TrimSpace(option)
		ending := strings.TrimRight(option, " .!?…")
		if option == "" || utf8.RuneCountInString(option) > 30 || strings.ContainsAny(option, "\r\n") || !strings.HasSuffix(ending, "요") {
			continue
		}
		penalty := 0.0
		for _, previous := range recent[max(0, len(recent)-24):] {
			penalty = max(penalty, captionSimilarity(option, previous))
		}
		// Avoid repeating the same theme when several photos are scored in a row.
		for _, term := range []string{"눈빛", "눈매", "시선", "미소", "표정", "분위기", "입술", "얼굴선", "존재감", "입가", "입매"} {
			if strings.Contains(option, term) {
				for _, previous := range recent[max(0, len(recent)-5):] {
					if strings.Contains(previous, term) {
						penalty += 0.15
						break
					}
				}
			}
		}
		for _, term := range []string{"머리", "의상", "배경", "손끝", "화보"} {
			if strings.Contains(option, term) {
				penalty += 0.4
			}
		}
		if penalty < bestPenalty {
			best, bestPenalty = option, penalty
		}
	}
	if best == "" {
		best = fallback
	}
	history.remember(best)
	return best
}

func handler(key, modelURL, captionModel string, client *http.Client) http.Handler {
	history := &captionHistory{}
	mux := http.NewServeMux()
	mux.HandleFunc("POST /score", func(w http.ResponseWriter, r *http.Request) {
		requestID := r.Header.Get("X-Request-Id")
		if requestID == "" {
			requestID = "internal"
		}
		w.Header().Set("Content-Type", "application/json; charset=utf-8")
		w.Header().Set("Cache-Control", "no-store")
		crop, err := io.ReadAll(http.MaxBytesReader(w, r.Body, 1<<20))
		if err != nil {
			w.WriteHeader(http.StatusBadRequest)
			_, _ = w.Write([]byte(`{"error":"invalid_crop"}`))
			return
		}
		cfg, err := jpeg.DecodeConfig(bytes.NewReader(crop))
		if err != nil || cfg.Width != 384 || cfg.Height != 384 {
			debugf("req=%s stage=crop_rejected bytes=%d", requestID, len(crop))
			w.WriteHeader(http.StatusBadRequest)
			_, _ = w.Write([]byte(`{"error":"invalid_crop"}`))
			return
		}
		result, err := scoreWithRetry(r.Context(), client, key, modelURL, crop, requestID, 17*time.Second)
		if err != nil {
			log.Printf("score failed: req=%s error=%v", requestID, err)
			w.WriteHeader(http.StatusBadGateway)
			_, _ = w.Write([]byte(`{"error":"model_unavailable"}`))
			return
		}
		if captionModel != "" && captionModel != "off" {
			captionCtx, cancel := context.WithTimeout(r.Context(), 10*time.Second)
			options, captionErr := captionOptions(captionCtx, client, key, modelURL, captionModel, crop, result.Score, requestID)
			cancel()
			if captionErr != nil {
				log.Printf("caption failed: req=%s error_type=%T", requestID, captionErr)
			}
			if debugLog && len(options) > 0 {
				lengths, polite := make([]int, len(options)), make([]bool, len(options))
				for i, option := range options {
					lengths[i] = utf8.RuneCountInString(strings.TrimSpace(option))
					polite[i] = strings.HasSuffix(strings.TrimRight(strings.TrimSpace(option), " .!?…"), "요")
				}
				debugf("req=%s stage=caption_candidates lengths=%v polite=%v", requestID, lengths, polite)
			}
			result.Comment = history.choose(options, result.Comment)
			debugf("req=%s stage=caption_final chars=%d options=%d", requestID, utf8.RuneCountInString(result.Comment), len(options))
		}
		_ = json.NewEncoder(w).Encode(result)
	})
	mux.HandleFunc("GET /health", func(w http.ResponseWriter, _ *http.Request) { w.WriteHeader(http.StatusNoContent) })
	return mux
}

func main() {
	key := os.Getenv("OPENROUTER_API_KEY")
	if key == "" {
		log.Fatal("OPENROUTER_API_KEY is required")
	}
	port := os.Getenv("PORT")
	if port == "" {
		port = "8080"
	}
	modelURL := os.Getenv("MODEL_URL")
	if modelURL == "" {
		modelURL = "https://openrouter.ai/api/v1/chat/completions"
	}
	server := &http.Server{Addr: os.Getenv("LISTEN_HOST") + ":" + port, Handler: handler(key, modelURL, os.Getenv("CAPTION_MODEL"), &http.Client{Timeout: 30 * time.Second}), ReadHeaderTimeout: 5 * time.Second, ReadTimeout: 10 * time.Second, WriteTimeout: 50 * time.Second}
	log.Printf("Face Score scorer listening on :%s", port)
	log.Fatal(server.ListenAndServe())
}
