package embedding

import (
	"context"
	"errors"
	"fmt"
	"net/url"

	"github.com/openai/openai-go/v2"
	"github.com/openai/openai-go/v2/option"
)

// OpenAICompatEmbedder implements Embedder on any OpenAI-compatible
// /embeddings endpoint: a local server (Ollama, vLLM, llama.cpp, LM Studio)
// or a hosted one. It is safe for concurrent use. GeminiEmbedder's warning
// about switching models on a non-empty index applies here too.
//
// Calls are never retried here and have no timeout of their own: a caller
// that queues work while the backend is down needs to see the failure
// immediately, and how long a cold local model may take to load is the
// caller's decision (set a deadline on ctx).
type OpenAICompatEmbedder struct {
	// service is built directly, not through openai.NewClient: that one
	// silently picks up OPENAI_API_KEY/OPENAI_BASE_URL from the environment,
	// which would send an unrelated OpenAI key to this endpoint.
	service openai.EmbeddingService
	model   string
}

// NewOpenAICompat creates an OpenAICompatEmbedder. baseURL includes the
// version path (e.g. "http://gpu-box:11434/v1"); apiKey may be empty, since
// local servers commonly need no authentication.
//
// Unlike openaicompat.New, an empty baseURL is an error rather than "the real
// OpenAI API": a missing config value must not send private text to a cloud.
func NewOpenAICompat(baseURL, apiKey, model string) (*OpenAICompatEmbedder, error) {
	if baseURL == "" {
		return nil, errors.New("embedding: openai-compatible base URL is required")
	}
	if u, err := url.Parse(baseURL); err != nil || (u.Scheme != "http" && u.Scheme != "https") || u.Host == "" {
		return nil, fmt.Errorf("embedding: openai-compatible base URL %q must be an absolute http(s) URL", baseURL)
	}
	if model == "" {
		return nil, errors.New("embedding: openai-compatible model is required")
	}
	opts := []option.RequestOption{option.WithBaseURL(baseURL), option.WithMaxRetries(0)}
	if apiKey != "" {
		opts = append(opts, option.WithAPIKey(apiKey))
	}
	return &OpenAICompatEmbedder{service: openai.NewEmbeddingService(opts...), model: model}, nil
}

// Embed returns the embedding vector for text. Backend errors are wrapped, so
// errors.As with *openai.Error still reaches the HTTP status.
func (e *OpenAICompatEmbedder) Embed(ctx context.Context, text string) ([]float32, error) {
	result, err := e.service.New(ctx, openai.EmbeddingNewParams{
		Model:          e.model,
		Input:          openai.EmbeddingNewParamsInputUnion{OfString: openai.String(text)},
		EncodingFormat: openai.EmbeddingNewParamsEncodingFormatFloat,
	})
	if err != nil {
		return nil, fmt.Errorf("embedding: openai-compatible embed: %w", err)
	}
	if len(result.Data) == 0 || len(result.Data[0].Embedding) == 0 {
		return nil, errors.New("embedding: openai-compatible backend returned no embeddings")
	}
	// The SDK decodes into float64; Embedder's contract is float32.
	values := result.Data[0].Embedding
	vector := make([]float32, len(values))
	for i, v := range values {
		vector[i] = float32(v)
	}
	return vector, nil
}
