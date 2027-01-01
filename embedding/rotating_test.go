package embedding

import (
	"context"
	"errors"
	"testing"
	"time"

	"github.com/stretchr/testify/require"
)

// scripted is an Embedder returning err (if set) or vector, counting calls.
type scripted struct {
	vector []float32
	err    error
	calls  int
}

func (s *scripted) Embed(context.Context, string) ([]float32, error) {
	s.calls++
	return s.vector, s.err
}

func TestRotating_FallsThroughToTheNextKey(t *testing.T) {
	bad := &scripted{err: errors.New("quota")}
	good := &scripted{vector: []float32{1, 2}}
	r, err := NewRotating("test", []Embedder{bad, good}, RotationConfig{}, nil)
	require.NoError(t, err)

	v, err := r.Embed(context.Background(), "x")

	require.NoError(t, err)
	require.Equal(t, []float32{1, 2}, v)
	require.Equal(t, 1, bad.calls)
	require.Equal(t, 1, good.calls)
}

func TestRotating_AllFailReturnsTheLastError(t *testing.T) {
	a := &scripted{err: errors.New("a down")}
	b := &scripted{err: errors.New("b down")}
	r, _ := NewRotating("test", []Embedder{a, b}, RotationConfig{}, nil)

	_, err := r.Embed(context.Background(), "x")

	require.ErrorContains(t, err, "b down")
	require.ErrorContains(t, err, "key #2")
}

func TestRotating_FailureBanSkipsTheKeyNextTime(t *testing.T) {
	bad := &scripted{err: errors.New("quota")}
	good := &scripted{vector: []float32{1}}
	r, _ := NewRotating("test", []Embedder{bad, good}, RotationConfig{FailureBan: time.Hour}, nil)

	_, err := r.Embed(context.Background(), "x")
	require.NoError(t, err)
	_, err = r.Embed(context.Background(), "y")
	require.NoError(t, err)

	require.Equal(t, 1, bad.calls, "the banned key is not retried")
	require.Equal(t, 2, good.calls)
}

func TestRotating_CancelledContextStopsRotation(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	a := &scripted{err: context.Canceled}
	b := &scripted{vector: []float32{1}}
	r, _ := NewRotating("test", []Embedder{a, b}, RotationConfig{}, nil)

	_, err := r.Embed(ctx, "x")

	require.ErrorIs(t, err, context.Canceled)
	require.Equal(t, 0, b.calls)
}

func TestNewRotating_RequiresEmbedders(t *testing.T) {
	_, err := NewRotating("test", nil, RotationConfig{}, nil)
	require.Error(t, err)
}
