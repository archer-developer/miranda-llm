package embedding

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/openai/openai-go/v2"
	"github.com/stretchr/testify/require"
)

var _ Embedder = (*OpenAICompatEmbedder)(nil)

// newTestEmbedder points an embedder at a fake backend served by handler.
func newTestEmbedder(t *testing.T, apiKey string, handler http.HandlerFunc) *OpenAICompatEmbedder {
	t.Helper()
	srv := httptest.NewServer(handler)
	t.Cleanup(srv.Close)
	e, err := NewOpenAICompat(srv.URL+"/v1", apiKey, "test-model")
	require.NoError(t, err)
	return e
}

func writeJSON(w http.ResponseWriter, status int, body string) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_, _ = w.Write([]byte(body))
}

func TestOpenAICompat_Embed(t *testing.T) {
	var path, auth string
	var body map[string]any
	var decodeErr error
	e := newTestEmbedder(t, "secret", func(w http.ResponseWriter, r *http.Request) {
		path, auth = r.URL.Path, r.Header.Get("Authorization")
		decodeErr = json.NewDecoder(r.Body).Decode(&body)
		writeJSON(w, http.StatusOK, `{"data":[{"index":0,"embedding":[0.5,-0.25]}]}`)
	})

	vector, err := e.Embed(context.Background(), "привет")

	require.NoError(t, err)
	require.NoError(t, decodeErr)
	require.Equal(t, []float32{0.5, -0.25}, vector)
	require.Equal(t, "/v1/embeddings", path)
	require.Equal(t, "Bearer secret", auth)
	require.Equal(t, map[string]any{"model": "test-model", "input": "привет", "encoding_format": "float"}, body)
}

func TestOpenAICompat_IgnoresOpenAIEnvironment(t *testing.T) {
	t.Setenv("OPENAI_API_KEY", "unrelated-key")
	t.Setenv("OPENAI_BASE_URL", "http://127.0.0.1:1/elsewhere")
	t.Setenv("OPENAI_ORG_ID", "org-unrelated")
	t.Setenv("OPENAI_PROJECT_ID", "proj-unrelated")
	var headers http.Header
	e := newTestEmbedder(t, "", func(w http.ResponseWriter, r *http.Request) {
		headers = r.Header.Clone()
		writeJSON(w, http.StatusOK, `{"data":[{"index":0,"embedding":[1]}]}`)
	})

	_, err := e.Embed(context.Background(), "text")

	require.NoError(t, err, "the request reached the configured server, not OPENAI_BASE_URL")
	require.Empty(t, headers.Get("Authorization"))
	require.Empty(t, headers.Get("OpenAI-Organization"))
	require.Empty(t, headers.Get("OpenAI-Project"))
}

func TestOpenAICompat_ErrorKeepsStatusAndIsNotRetried(t *testing.T) {
	calls := 0
	e := newTestEmbedder(t, "", func(w http.ResponseWriter, _ *http.Request) {
		calls++
		writeJSON(w, http.StatusServiceUnavailable, `{"error":{"message":"loading model"}}`)
	})

	_, err := e.Embed(context.Background(), "text")

	var apiErr *openai.Error
	require.ErrorAs(t, err, &apiErr)
	require.Equal(t, http.StatusServiceUnavailable, apiErr.StatusCode)
	require.Equal(t, 1, calls)
}

func TestOpenAICompat_EmptyResult(t *testing.T) {
	e := newTestEmbedder(t, "", func(w http.ResponseWriter, _ *http.Request) {
		writeJSON(w, http.StatusOK, `{"data":[]}`)
	})

	_, err := e.Embed(context.Background(), "text")

	require.ErrorContains(t, err, "no embeddings")
}

func TestNewOpenAICompat_RequiresBaseURLAndModel(t *testing.T) {
	_, err := NewOpenAICompat("", "", "test-model")
	require.ErrorContains(t, err, "base URL")

	_, err = NewOpenAICompat("http://localhost/v1", "", "")
	require.ErrorContains(t, err, "model")

	for _, bad := range []string{"localhost:11434/v1", "ftp://host/v1", "http://", "://x"} {
		_, err = NewOpenAICompat(bad, "", "m")
		require.ErrorContains(t, err, "absolute http(s) URL", bad)
	}
}
