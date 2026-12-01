# Swift Concurrency

Swift provides structured concurrency through async/await.

Actors protect mutable state from concurrent access.
The MainActor ensures that UI-related operations execute
on the main actor.

Sendable describes values that can safely cross
concurrency isolation boundaries.