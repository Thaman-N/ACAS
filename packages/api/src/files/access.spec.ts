import { PermissionBits, ResourceType } from 'librechat-data-provider';
import { canAccessFile, hasAgentBasedFileAccess } from './access';

const params = { userId: 'user-1', role: 'USER', fileId: 'file-1', fileOwner: 'owner-1' };

// The renderer and download route must use the same tenant/owner/agent decision.
describe('canAccessFile', () => {
  const file = { file_id: 'file-1', user: 'user-1', tenantId: 'tenant-a' };
  const makeDeps = () => ({
    getAgents: jest.fn(async () => [{ _id: 'agent-a', id: 'a', author: 'user-1' }]),
    getResourcePermissionsMap: jest.fn(async () => new Map<string, number>()),
  });

  it.each([undefined, 'tenant-b'])(
    'denies a tenant-scoped file to tenant %s before owner/agent shortcuts',
    async (tenantId) => {
      const deps = makeDeps();
      await expect(canAccessFile({ userId: 'user-1', tenantId, file }, deps)).resolves.toBe(false);
      expect(deps.getAgents).not.toHaveBeenCalled();
      expect(deps.getResourcePermissionsMap).not.toHaveBeenCalled();
    },
  );

  it('denies missing authentication before reading agent ACLs', async () => {
    const deps = makeDeps();
    await expect(canAccessFile({ file }, deps)).resolves.toBe(false);
    expect(deps.getAgents).not.toHaveBeenCalled();
  });

  it('allows same-tenant owners without agent lookups, including database IDs', async () => {
    const deps = makeDeps();
    await expect(
      canAccessFile(
        {
          userId: 'user-1',
          tenantId: 'tenant-a',
          file: {
            ...file,
            user: { toString: () => 'user-1' },
            tenantId: { toString: () => 'tenant-a' },
          },
        },
        deps,
      ),
    ).resolves.toBe(true);
    expect(deps.getAgents).not.toHaveBeenCalled();
  });

  it('preserves access to owned legacy files without a tenant', async () => {
    await expect(
      canAccessFile(
        { userId: 'user-1', tenantId: 'tenant-a', file: { ...file, tenantId: null } },
        makeDeps(),
      ),
    ).resolves.toBe(true);
  });

  it('delegates same-tenant shared files to existing agent ACLs', async () => {
    const deps = makeDeps();
    await expect(
      canAccessFile(
        {
          userId: 'user-1',
          role: 'USER',
          tenantId: 'tenant-a',
          file: { ...file, user: 'other-user' },
        },
        deps,
      ),
    ).resolves.toBe(true);
    expect(deps.getAgents).toHaveBeenCalledTimes(1);
  });

  it('denies ownerless files and failed ACL lookups', async () => {
    const deps = makeDeps();
    await expect(
      canAccessFile(
        { userId: 'user-1', tenantId: 'tenant-a', file: { ...file, user: null } },
        deps,
      ),
    ).resolves.toBe(false);
    expect(deps.getAgents).not.toHaveBeenCalled();
    deps.getAgents.mockRejectedValueOnce(new Error('private backend details'));
    await expect(
      canAccessFile(
        { userId: 'user-1', tenantId: 'tenant-a', file: { ...file, user: 'other-user' } },
        deps,
      ),
    ).resolves.toBe(false);
  });
});

describe('hasAgentBasedFileAccess', () => {
  it('reads permissions for every shared agent in one batch', async () => {
    const getResourcePermissionsMap = jest.fn(
      async () => new Map([['agent-b', PermissionBits.VIEW]]),
    );
    const deps = {
      getAgents: jest.fn(async () => [
        { _id: 'agent-a', id: 'a', author: 'someone' },
        { _id: 'agent-b', id: 'b', author: 'someone-else' },
        { _id: 'agent-c', id: 'c', author: null },
      ]),
      getResourcePermissionsMap,
    };

    await expect(hasAgentBasedFileAccess(params, deps)).resolves.toBe(true);
    expect(getResourcePermissionsMap).toHaveBeenCalledTimes(1);
    expect(getResourcePermissionsMap).toHaveBeenCalledWith({
      userId: 'user-1',
      role: 'USER',
      resourceType: ResourceType.AGENT,
      resourceIds: ['agent-a', 'agent-b'],
    });
  });

  it('grants authors without a permission read', async () => {
    const getResourcePermissionsMap = jest.fn(async () => new Map<string, number>());
    const deps = {
      getAgents: jest.fn(async () => [{ _id: 'agent-a', id: 'a', author: 'user-1' }]),
      getResourcePermissionsMap,
    };

    await expect(hasAgentBasedFileAccess(params, deps)).resolves.toBe(true);
    expect(getResourcePermissionsMap).not.toHaveBeenCalled();
  });

  it('denies when no shared agent grants VIEW or the permission read fails', async () => {
    const getAgents = jest.fn(async () => [{ _id: 'agent-a', id: 'a', author: 'someone' }]);

    await expect(
      hasAgentBasedFileAccess(params, {
        getAgents,
        getResourcePermissionsMap: async () => new Map([['agent-a', 0]]),
      }),
    ).resolves.toBe(false);
    await expect(
      hasAgentBasedFileAccess(params, {
        getAgents,
        getResourcePermissionsMap: async () => {
          throw new Error('acl down');
        },
      }),
    ).resolves.toBe(false);
  });
});
