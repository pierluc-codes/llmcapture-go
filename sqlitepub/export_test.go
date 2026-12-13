package sqlitepub

import "database/sql"

// DB is p's pool, for tests to inspect its connections.
func DB(p *Publisher) *sql.DB { return p.db }
