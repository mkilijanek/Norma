package tool

// resetSyncManager makes the next syncManager() call build a fresh manager and
// returns a function that cleans that one up and puts the previous one back.
func resetSyncManager() (restore func()) {
	syncMu.Lock()
	old := syncShared
	syncShared = nil
	syncMu.Unlock()
	return func() {
		syncMu.Lock()
		defer syncMu.Unlock()
		syncShared.Cleanup()
		syncShared = old
	}
}
