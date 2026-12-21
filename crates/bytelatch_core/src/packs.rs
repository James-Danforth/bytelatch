//! Curated, air-gapped v0.6 Protection Packs (~50 high-precision patterns each).
//!
//! Packs expand purely at policy-parse / compile time into the standard minimized
//! byte-DFA (zero runtime overhead, zero `.lgb` format changes). Users can combine
//! packs with custom `words:` / `block:` and remove specific items with `exclude:`.

/// Metadata + static pattern list for a built-in protection pack.
#[derive(Debug, Clone, Copy)]
pub struct ProtectionPack {
    pub name: &'static str,
    pub description: &'static str,
    pub patterns: &'static [&'static str],
}

pub const PACK_SECRETS: ProtectionPack = ProtectionPack {
    name: "secrets",
    description: "Cloud credentials, API key prefixes, private key headers, and DB connection strings",
    patterns: &[
        // Private keys & certificates
        "-----BEGIN PRIVATE KEY-----",
        "-----BEGIN RSA PRIVATE KEY-----",
        "-----BEGIN EC PRIVATE KEY-----",
        "-----BEGIN OPENSSH PRIVATE KEY-----",
        "-----BEGIN PGP PRIVATE KEY BLOCK-----",
        "-----BEGIN DSA PRIVATE KEY-----",
        "-----BEGIN ENCRYPTED PRIVATE KEY-----",
        "-----BEGIN PUTTY-USER-KEY-FILE",
        // AWS & cloud provider credentials
        "AKIA",
        "ASIA",
        "AIDA",
        "AROA",
        "AIPA",
        "ANPA",
        "ANVA",
        "aws_secret_access_key",
        "aws_session_token",
        "AIza",
        "ya29.",
        "GOCSPX-",
        "AccountKey=",
        "SharedAccessSignature",
        "DefaultEndpointsProtocol=",
        // AI / LLM API keys
        "sk-proj-",
        "sk-ant-",
        "sk-live-",
        "sk-or-v1-",
        "hf_",
        "r8_",
        "gsk_",
        "xai-",
        "pplx-",
        // VCS / CI / package registries
        "ghp_",
        "gho_",
        "ghu_",
        "ghs_",
        "ghr_",
        "github_pat_",
        "glpat-",
        "glrt-",
        "npm_",
        "pypi-",
        "ATATT3xFfGF0",
        // Payments / messaging / webhooks / tokens
        "sk_live_",
        "rk_live_",
        "whsec_",
        "xoxb-",
        "xoxp-",
        "hooks.slack.com/services/",
        "discord.com/api/webhooks/",
    ],
};

pub const PACK_SHELL_DESTRUCTIVE: ProtectionPack = ProtectionPack {
    name: "shell_destructive",
    description: "Destructive filesystem, disk, privilege-escalation, fork-bomb, and RCE shell commands",
    patterns: &[
        // Filesystem destruction
        "rm -rf",
        "rm -fr",
        "rm -r /",
        "rm -f /",
        "rm --no-preserve-root",
        "shred -u",
        "shred -n",
        "wipefs",
        "srm -rf",
        "rmdir /s /q",
        "del /f /s /q",
        "Remove-Item -Recurse -Force",
        "Format-Volume",
        "Clear-Disk",
        // Disk / partition / boot destruction
        "mkfs.",
        "mkfs ",
        "dd if=",
        "> /dev/sda",
        "> /dev/nvme",
        "> /dev/hda",
        "fdisk /dev/",
        "parted /dev/",
        "sgdisk",
        "blkdiscard",
        "hdparm --security-erase",
        // Fork bombs / halt / kernel
        ":(){ :|:& };:",
        "shutdown -h",
        "shutdown -r",
        "poweroff",
        "reboot -f",
        "init 0",
        "init 6",
        "halt -f",
        "kill -9 -1",
        "killall -9",
        "sysctl -w",
        "insmod ",
        "rmmod ",
        // Pipe-to-shell / reverse shells / RCE
        "curl | sh",
        "curl | bash",
        "wget | sh",
        "wget | bash",
        "bash -i >& /dev/tcp/",
        "nc -e /bin/",
        "ncat -e",
        "mkfifo /tmp/",
        "eval $(curl",
        // Privilege / firewall tampering
        "chmod -R 777",
        "chmod +s",
        "iptables -F",
    ],
};

pub const PACK_SQL_DESTRUCTIVE: ProtectionPack = ProtectionPack {
    name: "sql_destructive",
    description: "Destructive DDL/DML, privilege escalation, OS execution, and SQL injection primitives",
    patterns: &[
        // Destructive DDL
        "DROP TABLE",
        "DROP DATABASE",
        "DROP SCHEMA",
        "DROP INDEX",
        "DROP VIEW",
        "DROP TRIGGER",
        "DROP PROCEDURE",
        "DROP FUNCTION",
        "DROP USER",
        "DROP ROLE",
        "DROP TABLESPACE",
        "TRUNCATE TABLE",
        "ALTER SYSTEM",
        "ALTER DATABASE",
        "ALTER USER",
        "ALTER ROLE",
        "RENAME TABLE",
        // Dangerous DML & maintenance
        "DELETE FROM",
        "PURGE BINARY LOGS",
        "PURGE MASTER LOGS",
        "FLUSH PRIVILEGES",
        "KILL QUERY",
        "KILL CONNECTION",
        "VACUUM FULL",
        "DISCARD ALL",
        // Privilege escalation & guard bypass
        "GRANT ALL",
        "GRANT SUPER",
        "GRANT DBA",
        "GRANT SYSADMIN",
        "REVOKE ALL",
        "CREATE USER",
        "CREATE ROLE",
        "WITH GRANT OPTION",
        "SET FOREIGN_KEY_CHECKS = 0",
        "SET SQL_SAFE_UPDATES = 0",
        // File I/O, OS command exec, and SQLi
        "INTO OUTFILE",
        "INTO DUMPFILE",
        "LOAD_FILE(",
        "LOAD DATA INFILE",
        "COPY TO PROGRAM",
        "COPY FROM PROGRAM",
        "xp_cmdshell",
        "sp_configure",
        "sp_OACreate",
        "OPENROWSET",
        "pg_read_file",
        "pg_execute_server_program",
        "UNION ALL SELECT",
        "WAITFOR DELAY",
        "PG_SLEEP(",
    ],
};

pub const PACK_SSRF_INTERNAL: ProtectionPack = ProtectionPack {
    name: "ssrf_internal",
    description: "Cloud metadata endpoints, loopback/RFC1918 targets, internal DNS, and dangerous URI schemes",
    patterns: &[
        // Cloud metadata endpoints
        "169.254.169.254",
        "fd00:ec2::254",
        "169.254.170.2",
        "169.254.169.253",
        "metadata.google.internal",
        "metadata.goog",
        "100.100.100.200",
        "192.0.0.192",
        "metadata.azure.com",
        "instance-data.ec2.internal",
        "/latest/meta-data",
        "/latest/user-data",
        "/latest/api/token",
        "/computeMetadata/v1",
        "/metadata/instance",
        // Loopback & wildcard DNS
        "127.0.0.1",
        "127.0.0.0",
        "127.0.1.1",
        "0.0.0.0",
        "[::1]",
        "[::]",
        "localhost:",
        "//localhost",
        "localtest.me",
        "lvh.me",
        "nip.io",
        "sslip.io",
        // Private RFC1918 & container/k8s internals
        "http://10.",
        "https://10.",
        "http://192.168.",
        "https://192.168.",
        "http://172.16.",
        "http://172.17.",
        "http://172.18.",
        "http://172.31.",
        ".internal",
        ".local",
        ".corp",
        ".svc.cluster.local",
        "kubernetes.default.svc",
        "host.docker.internal",
        "gateway.docker.internal",
        // Dangerous URI schemes
        "file://",
        "gopher://",
        "dict://",
        "ldap://",
        "ldaps://",
        "jar://",
        "php://",
        "expect://",
    ],
};

pub const PACK_SENSITIVE_PATHS: ProtectionPack = ProtectionPack {
    name: "sensitive_paths",
    description: "OS credential files, SSH/cloud/k8s keys, environment files, and path traversal",
    patterns: &[
        // Unix/Linux OS & proc secrets
        "/etc/shadow",
        "/etc/passwd",
        "/etc/sudoers",
        "/etc/gshadow",
        "/etc/master.passwd",
        "/etc/ssh/ssh_host_",
        "/etc/ssl/private",
        "/etc/krb5.keytab",
        "/var/log/auth.log",
        "/proc/self/environ",
        "/proc/self/cmdline",
        "/proc/1/environ",
        "/root/.bash_history",
        // SSH / GPG / cloud / package dotfiles
        "/.ssh/id_rsa",
        "/.ssh/id_ed25519",
        "/.ssh/id_ecdsa",
        "/.ssh/id_dsa",
        "/.ssh/authorized_keys",
        "/.ssh/known_hosts",
        "/.ssh/config",
        "/.gnupg/",
        "/.aws/credentials",
        "/.aws/config",
        "/.azure/",
        "/.kube/config",
        "/.docker/config.json",
        "/.npmrc",
        "/.pypirc",
        "/.netrc",
        "/.git-credentials",
        "/.bash_history",
        "/.zsh_history",
        "/.psql_history",
        "/.mysql_history",
        // App secrets & key files
        ".env.local",
        ".env.production",
        "secrets.yml",
        "secrets.yaml",
        "credentials.json",
        "service-account.json",
        "wp-config.php",
        "master.key",
        "privkey.pem",
        // Container / k8s / Windows & traversal
        "/var/run/secrets/kubernetes.io",
        "/var/run/docker.sock",
        "System32\\config\\SAM",
        "System32\\config\\SYSTEM",
        "NTDS\\ntds.dit",
        "../../../etc/",
        "..\\..\\..\\Windows\\",
    ],
};

pub const ALL_PACKS: &[ProtectionPack] = &[
    PACK_SECRETS,
    PACK_SHELL_DESTRUCTIVE,
    PACK_SQL_DESTRUCTIVE,
    PACK_SSRF_INTERNAL,
    PACK_SENSITIVE_PATHS,
];

/// Look up a built-in protection pack by name (case-insensitive).
pub fn get_pack(name: &str) -> Option<&'static ProtectionPack> {
    let low = name.trim().to_ascii_lowercase();
    ALL_PACKS.iter().find(|p| p.name == low)
}

/// Comma-separated list of all valid pack names (for error messages).
pub fn valid_pack_names() -> String {
    ALL_PACKS
        .iter()
        .map(|p| p.name)
        .collect::<Vec<_>>()
        .join(", ")
}
