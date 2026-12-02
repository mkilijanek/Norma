//go:build windows

package mcp

func processAlive(int) bool { return false }
func syscallKill(int)       {}
