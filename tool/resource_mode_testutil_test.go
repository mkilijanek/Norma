package tool

// resetRequiredSyncManager makes the next requiredSyncManager(nil) call build a
// fresh manager and returns a function that cleans that one up and restores the
// previous one, so a cached manager from one test cannot satisfy another.
func resetRequiredSyncManager() (restore func()) {
	reqSyncMu.Lock()
	old := reqSyncShared
	reqSyncShared = nil
	reqSyncMu.Unlock()
	return func() {
		reqSyncMu.Lock()
		defer reqSyncMu.Unlock()
		if reqSyncShared != nil {
			reqSyncShared.Cleanup()
		}
		reqSyncShared = old
	}
}
