package embedding

import (
	"context"
	"errors"
	"fmt"
	"log/slog"
	"time"

	"github.com/archer-developer/miranda-llm/keyrotation"
)

// RotationConfig tunes Rotating. The zero value tries every key once, with
// no cooldown and no bans.
type RotationConfig struct {
	// Cycles is how many passes over the key list one Embed call makes
	// (<= 0 means 1).
	Cycles int
	// Cooldown is the pause between passes.
	Cooldown time.Duration
	// FailureBan takes a key that just failed out of rotation for this
	// long, so later calls start with the keys that work (0 = no bans).
	FailureBan time.Duration
}

// Rotating is an Embedder over several embedders of the same model, one per
// API key (the embedding counterpart of the chat providers' api_key_envs):
// each Embed call tries them in order through keyrotation.Run and returns
// the first success. Every backend error moves on to the next key, since
// the embedders don't expose their error classes uniformly; only the
// caller's own cancellation stops the rotation at once.
//
// All embedders must produce vectors of the same model: mixing models puts
// incompatible vectors into one index (see GeminiEmbedder). Safe for
// concurrent use.
type Rotating struct {
	embedders []Embedder
	cfg       RotationConfig
	bans      *keyrotation.Banlist
	logger    *slog.Logger
	label     string
}

// NewRotating builds a Rotating over embedders, which must not be empty.
// label names it in the rotation's log line and errors. A nil logger falls
// back to slog.Default().
func NewRotating(label string, embedders []Embedder, cfg RotationConfig, logger *slog.Logger) (*Rotating, error) {
	if len(embedders) == 0 {
		return nil, errors.New("embedding: rotating embedder needs at least one embedder")
	}
	if logger == nil {
		logger = slog.Default()
	}
	return &Rotating{embedders: embedders, cfg: cfg, bans: keyrotation.NewBanlist(), logger: logger, label: label}, nil
}

// Embed implements Embedder.
func (r *Rotating) Embed(ctx context.Context, text string) ([]float32, error) {
	var vector []float32
	err := keyrotation.Run(ctx, r.logger, r.label, len(r.embedders),
		keyrotation.Config{Cycles: r.cfg.Cycles, Cooldown: r.cfg.Cooldown}, r.bans,
		func(err error) (bool, time.Duration) {
			if ctx.Err() != nil {
				return false, 0
			}
			return true, r.cfg.FailureBan
		},
		func(ctx context.Context, i int) error {
			v, err := r.embedders[i].Embed(ctx, text)
			if err != nil {
				return fmt.Errorf("key #%d: %w", i+1, err)
			}
			vector = v
			return nil
		})
	if err != nil {
		return nil, err
	}
	return vector, nil
}
